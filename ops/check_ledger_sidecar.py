"""ops/check_ledger_sidecar.py — 台账备份「写时自证」存活性日检（q-602，只读）

为什么要有它：
    ``ops/check_ledger.py`` 管的是「台账有没有断更」，它读的是 ``daily_snapshots.json``；
    ``scripts/ledger_backup.py`` 每次落盘会写两份东西：``<台账名>.bak-<mtime>`` 与 ``<bak>.sha256``。
    sidecar 只有两行（``sha256=`` / ``records=``），却是**唯一能离线证明「这份备份写出来之后
    没被人动过」的材料**：``.bak`` 自己的 mtime 被 ``os.utime`` 对齐成「台账版本时间」，
    它只能说明「备份的是哪一版」，说明不了「什么时候写出来、写出来以后变没变」。

    历史现状（2026-12-07 实测）：``data/reports/forward_ledger/`` 下 2 份备份、**0 个 sidecar**。
    也就是说两份备份谁都能改，改完审计（``scripts/ledger_backup_audit.py``）也只会判
    "missing（无 sidecar → 不可离线自证）"——证据本身不成立，但没有任何东西每天提醒这一点。
    本脚本就是那条每日一问：**今天有没有一份备份能自证自己是写时原样？**

判据（全部只读，不写任何文件）：
    - 扫描 ``<ledger-dir>/*.sha256``（sidecar 名 = ``<bak>.sha256``），逐个回指同名 ``.bak``：
        verified          记录哈希 == 备份实际字节哈希（records 也一致/未记）
        records_mismatch  哈希一致、records 不符 → 记账错，**不改 rc**（hash 才是自证主键）
        hash_mismatch     哈希不符 → 备份写出后被改/被覆盖 → rc=1（自证失败）
        malformed         sidecar 读不出 64 位哈希（截断/占位符/空文件）→ rc=1（无法自证）
        orphan            对应 ``.bak`` 不存在 → 单独计数 → rc=1（自证悬空：备份被删/被挪）
    - 「与最新 ``.bak-*`` 的配对」：按 **mtime** 取最新备份（名字里的时间在历史手工备份上不可信），
      报告这份最新备份有没有 sidecar、核验结果是什么——最新一版不能自证，等于今天新写的备份没有证书。
    - sidecar 为 0 → rc=1，文本必须写出「备份自证缺失＝写侧未接线或旁路写入」：
      要么 22:30 那条链路根本没调 ``ledger_backup.py --apply``（写侧未接线），
      要么备份是旁路手工 Copy-Item 出来的（旁路写入）。
    - 台账目录不存在 → rc=2（连台账都没有，这不是本检查能判的事）。
    - 不带 ``.bak-`` 前缀的 ``*.sha256`` 一律按孤儿计：它指向的文件按约定命名不存在。

    rc：0 全部可自证（≥1 sidecar、全 verified、无孤儿/malformed）｜1 自证缺失/失败｜2 目录缺失。

    ``--json`` 额外给出 ``health`` 片段（key=ledger_sidecar），供 watchdog / 日报原样并入
    ``data/logs/system_health.json``——本脚本自己**不写**健康快照，接线是另一件事。

用法（纯标准库，不导入 pipeline）：
    python ops/check_ledger_sidecar.py
    python ops/check_ledger_sidecar.py --json
    python ops/check_ledger_sidecar.py --ledger-dir <dir>     # 单测用
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from datetime import datetime
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
LEDGER_DIR = ROOT / "data" / "reports" / "forward_ledger"
SIDECAR_SUFFIX = ".sha256"
#: 与 scripts/ledger_backup_audit.py 同口径：截断/占位符不算数，只认完整 64 位十六进制
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
#: 验收口径写死的文案，缺 sidecar 时文本输出里必须出现这一句（别改措辞）
MISSING_TEXT = "备份自证缺失＝写侧未接线或旁路写入"

RC_OK = 0
RC_BAD = 1
RC_NO_DIR = 2


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts).strftime("%Y-%m-%dT%H:%M:%S")


def read_sidecar(path: Path) -> tuple[dict, str]:
    """解析 ``<bak>.sha256``：只认 ``key=value`` 行（``#`` 与空行忽略，未知键忽略）。

    返回 ({"sha256": str|None, "records": int|None}, error)；error 非空 = 内容不足以下判断。
    """
    out: dict = {"sha256": None, "records": None}
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        return out, f"unreadable: {type(exc).__name__}"
    errs: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = (s.strip() for s in line.split("=", 1))
        if key == "sha256":
            if SHA256_RE.match(val.lower()):
                out["sha256"] = val.lower()
            else:
                errs.append(f"sha256 不是 64 位十六进制（{val[:16]!r}）")
        elif key == "records":
            try:
                out["records"] = int(val)
            except ValueError:
                errs.append(f"records 不是整数（{val[:16]!r}）")
    if out["sha256"] is None and not errs:
        errs.append("缺 sha256 行")
    return out, "; ".join(errs)


def record_count(raw: bytes) -> int | None:
    """备份里的记录数；读不出返回 None（只影响 records 比对，不影响哈希判定）。"""
    try:
        payload = json.loads(raw.decode("utf-8-sig"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    if isinstance(payload, list):
        return len(payload)
    if isinstance(payload, dict):
        for key in ("records", "items", "snapshots"):
            if isinstance(payload.get(key), list):
                return len(payload[key])
    return None


def latest_bak(ledger_dir: Path) -> Path | None:
    """同目录 ``*.bak-*`` 里按 mtime 取最新（sidecar 不算备份；同刻按名字倒序定序）。"""
    best: Path | None = None
    best_ns: int | None = None
    for p in ledger_dir.glob("*.bak-*"):
        if p.name.endswith(SIDECAR_SUFFIX) or not p.is_file():
            continue
        ns = p.stat().st_mtime_ns
        if best_ns is None or ns > best_ns or (ns == best_ns and p.name > best.name):
            best, best_ns = p, ns
    return best


def check_one(bak: Path) -> dict:
    """核验一份 sidecar → 备份。sidecar 路径由 bak 推出，调用方保证它存在。"""
    side = bak.with_name(bak.name + SIDECAR_SUFFIX)
    parsed, err = read_sidecar(side)
    side_mtime = side.stat().st_mtime_ns / 1e9
    base = {"sidecar": side.name, "bak": bak.name, "sidecar_mtime": _iso(side_mtime),
            "recorded_sha256": parsed.get("sha256"), "records": parsed.get("records"),
            "actual_sha256": None, "actual_records": None, "warn": []}
    if err:
        return {**base, "state": "malformed", "error": err}
    try:
        raw = bak.read_bytes()
    except OSError as exc:
        return {**base, "state": "malformed", "error": f"备份读不出：{type(exc).__name__}"}
    actual = hashlib.sha256(raw).hexdigest()
    actual_records = record_count(raw)
    bak_mtime = bak.stat().st_mtime_ns / 1e9
    base.update(actual_sha256=actual, actual_records=actual_records,
                written_lag_s=round(side_mtime - bak_mtime, 3))
    # sidecar 的 mtime 才是「真写出时刻」（.bak 的 mtime 被 utime 对齐成台账版本时间）。
    # 它早于备份版本时间 → 证书比被证的东西还老，按可疑记一条（不改 rc，哈希照样算）。
    if side_mtime < bak_mtime:
        base["warn"].append(f"sidecar 比备份版本时间早 {abs(round(side_mtime - bak_mtime, 3))}s")
    if parsed["sha256"] != actual:
        return {**base, "state": "hash_mismatch"}
    if parsed["records"] is not None and actual_records is not None and parsed["records"] != actual_records:
        base["warn"].append(f"records 记账 {parsed['records']} vs 实际 {actual_records}（hash 一致，记账错）")
        return {**base, "state": "records_mismatch"}
    return {**base, "state": "verified"}


def review(ledger_dir: Path) -> dict:
    ledger_dir = Path(ledger_dir)
    now = datetime.now().isoformat(timespec="seconds")
    result: dict = {
        "checked_at": now, "ledger_dir": str(ledger_dir), "status": None, "rc": RC_OK,
        "count": 0, "paired": 0, "latest_sidecar_mtime": None, "sidecars": [], "orphans": [],
        "hash_mismatch": 0, "malformed": 0, "records_mismatch": 0,
        "latest_bak": None, "baks": 0, "uncovered_baks": [], "missing_text": "", "why": "",
    }
    if not ledger_dir.is_dir():
        result.update(status="no_dir", rc=RC_NO_DIR,
                      why=f"台账目录不存在：{ledger_dir}")
        return result

    baks = sorted(p for p in ledger_dir.glob("*.bak-*")
                  if p.is_file() and not p.name.endswith(SIDECAR_SUFFIX))
    result["baks"] = len(baks)
    covered: set[str] = set()

    sides = sorted(p for p in ledger_dir.glob("*" + SIDECAR_SUFFIX) if p.is_file())
    result["count"] = len(sides)
    for side in sides:
        baked_name = side.name[: -len(SIDECAR_SUFFIX)]
        bak = ledger_dir / baked_name
        if not bak.is_file():
            result["orphans"].append(side.name)
            continue
        covered.add(bak.name)
        row = check_one(bak)
        result["sidecars"].append(row)
        state = row["state"]
        if state == "hash_mismatch":
            result["hash_mismatch"] += 1
        elif state == "malformed":
            result["malformed"] += 1
        elif state == "records_mismatch":
            result["records_mismatch"] += 1
    if sides:
        result["latest_sidecar_mtime"] = _iso(max(p.stat().st_mtime_ns for p in sides) / 1e9)
    result["paired"] = len(result["sidecars"])

    latest = latest_bak(ledger_dir)
    if latest is not None:
        side_of_latest = latest.with_name(latest.name + SIDECAR_SUFFIX)
        verified = any(r["bak"] == latest.name and r["state"] == "verified"
                       for r in result["sidecars"])
        result["latest_bak"] = {"name": latest.name, "mtime": _iso(latest.stat().st_mtime),
                               "has_sidecar": side_of_latest.is_file(), "verified": verified}
    result["uncovered_baks"] = [p.name for p in baks if p.name not in covered]

    if result["count"] == 0:
        result.update(status="no_sidecar", rc=RC_BAD, missing_text=MISSING_TEXT,
                      why=f"0 个 .sha256：{result['baks']} 份备份的写时原样无从证明")
    elif result["orphans"]:
        result.update(status="defect", rc=RC_BAD,
                      why=f"孤儿 sidecar {len(result['orphans'])} 个（对应 .bak 不在，自证悬空）")
    elif result["hash_mismatch"] or result["malformed"]:
        result.update(status="defect", rc=RC_BAD,
                      why=f"自证失败：hash 不符 {result['hash_mismatch']} 个、不可解析 {result['malformed']} 个")
    else:
        result.update(status="ok", rc=RC_OK,
                      why=f"{result['count']} 个 sidecar 全部对上实际字节")
    # 有 sidecar 但最新那份备份仍无证书 → 今天这一版依然不可自证（rc 不变，除非一个都没有）
    if result["latest_bak"] and not result["latest_bak"]["has_sidecar"] and result["count"]:
        result["why"] += f"；最新备份 {result['latest_bak']['name']} 无 sidecar"
    return result


def health_fragment(r: dict) -> dict:
    """给 watchdog / 日报的现成片段：只讲「今天备份能不能自证」，不掺台账断更判定。"""
    return {"status": r["status"], "rc": r["rc"], "warn": r["rc"] != RC_OK,
            "count": r["count"], "paired": r["paired"], "latest_sidecar_mtime": r["latest_sidecar_mtime"],
            "hash_mismatch": r["hash_mismatch"], "malformed": r["malformed"],
            "orphans": len(r["orphans"]), "uncovered_baks": len(r["uncovered_baks"]),
            "latest_bak": (r["latest_bak"] or {}).get("name"),
            "latest_bak_verified": bool((r["latest_bak"] or {}).get("verified")),
            "checked_at": r["checked_at"], "why": r["why"]}


def render(r: dict) -> str:
    head = (f"台账备份自证日检｜sidecar {r['count']}（配对 {r['paired']}）"
            f"｜最近 {r['latest_sidecar_mtime'] or '—'}｜备份 {r['baks']} 份")
    lines = [head]
    if r["rc"] == RC_NO_DIR:
        return "\n".join([head, f"  {r['why']}", f"退出码 {r['rc']}（2=台账目录不存在）"])
    if r["latest_bak"]:
        lb = r["latest_bak"]
        mark = "verified" if lb["verified"] else ("有 sidecar 但未通过核验" if lb["has_sidecar"] else "无 sidecar")
        lines.append(f"  最新备份 {lb['name']}（mtime {lb['mtime']}）→ {mark}")
    for row in r["sidecars"]:
        lines.append(f"  {row['sidecar']}｜{row['state']}"
                     + (f"｜{row['error']}" if row.get("error") else "")
                     + (f"｜{'；'.join(row['warn'])}" if row.get("warn") else ""))
    if r["orphans"]:
        lines.append(f"  孤儿 sidecar {len(r['orphans'])}：{'、'.join(r['orphans'])}")
    if r["uncovered_baks"]:
        lines.append(f"  无 sidecar 的备份 {len(r['uncovered_baks'])}：{'、'.join(r['uncovered_baks'])}")
    lines.append(f"  {r['why']}")
    if r["missing_text"]:
        lines.append(f"  → {MISSING_TEXT}（要么 22:30 链路没调 ledger_backup.py --apply，要么备份是旁路手工拷出来的）")
    lines.append(f"退出码 {r['rc']}（0=可自证｜1=自证缺失/失败｜2=目录不存在）")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="台账备份 sidecar 存活性日检（只读）")
    ap.add_argument("--ledger-dir", type=Path, default=LEDGER_DIR)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    r = review(args.ledger_dir)
    if args.json:
        payload = {**r, "health": {"ledger_sidecar": health_fragment(r)}}
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(render(r))
    return r["rc"]


if __name__ == "__main__":
    raise SystemExit(main())
