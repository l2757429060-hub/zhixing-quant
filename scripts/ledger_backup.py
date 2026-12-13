#!/usr/bin/env python
"""scripts/ledger_backup.py — 统一台账备份入口（.bak 名字取 mtime + sha256 sidecar）

为什么要有它（b-433 / q-547）：`data/reports/forward_ledger/` 下的 `daily_snapshots.json.bak-*`
一直是**手工** `Copy-Item` 出来的，名字里的时间是人手敲的，于是出现
`daily_snapshots.json.bak-20261207_0708_selfclean`（名字 07:08、实际 mtime 更晚）这种
「name_ahead」——名字说 07:08，文件却是 07:2x 写的。审计（`scripts/ledger_backup_audit.py`）
再准也只能报差异，根子在**命名没有绑定写入时刻**。

本脚本把命名收成一条：名字一律取 `os.stat().st_mtime`，同一次落盘再写一个
`<bak>.sha256`（只含台账 hash 与记录数），让「备份是哪一版、多少条记录」可离线自证。

    python scripts/ledger_backup.py                          # dry-run：需要备份才打印目标名
    python scripts/ledger_backup.py --check                  # 只判「该不该备份」：rc=0 需要｜rc=1 不需要
    python scripts/ledger_backup.py --apply                  # 真写（不删旧备份）
    python scripts/ledger_backup.py --tag selfclean --apply   # 带标签
    python scripts/ledger_backup.py --ledger <path> --json    # 指定台账 / 机器可读

「该不该备份」（q-562）：台账 mtime 比目录里最新一份 ``.bak-*``（按 **mtime** 排序，不是按名字）
**新** 才提示备份。没有备份、或台账比最新备份旧/同刻，都不再往 stdout 吐目标名——
否则每次无脑跑一遍就多一份同样的副本，备份目录迟早变成「谁也不知道哪份对应哪版」的垃圾场。
名字里的时间在历史手工备份上本来就不可信（07:08 那份实为 06:57 写），所以排序只看 mtime。

退出码：0 成功（dry-run 亦 0；已是最新备份也是 0 = 无事可做）｜2 台账缺失/空文件/解析不出记录数（不写出）
｜3 目标同名已存在（拒绝覆盖）｜4 写入后自检失败。``--check`` 专用：0 需要备份｜1 不需要（rc=2 台账不可用）。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LEDGER = "data/reports/forward_ledger/daily_snapshots.json"

RC_OK = 0
RC_BAD_LEDGER = 2
RC_TARGET_EXISTS = 3
RC_CHECK_NEEDED = 0   # --check：需要备份（与命令行「无异常」同码，便于 if 直接判）
RC_CHECK_SKIPPED = 1  # --check：不需要备份

# 与 scripts/ledger_backup_audit.py 的 NAME_RE 同口径，改一处必须改两处
NAME_RE = re.compile(r"\.bak-(?P<ymd>\d{8})_(?P<hm>\d{4})(?P<sec>\d{2})?(?:_(?P<tag>[A-Za-z0-9_-]+))?$")

TAG_RE = re.compile(r"^[A-Za-z0-9_-]+$")

#: sidecar 名是 ``<bak>.sha256``，前缀含 ``.bak-``：算「最新备份」时必须排除，否则拿它当备份比 mtime。
SIDECAR_SUFFIX = ".sha256"

REASON_TEXT = {
    "no_backup": "目录里还没有任何 .bak 备份 → 需要备份",
    "ledger_newer": "台账 mtime 比最新备份新 → 需要备份",
    "same_version": "台账 mtime 与最新备份相同（这一版已备份过）→ 不必备份",
    "ledger_older": "台账 mtime 竟比最新备份还旧 → 不备份（疑台账被旧版覆盖，先核对再动）",
    "bad_ledger": "台账不可用 → 不备份",
}


def count_records(payload) -> int | None:
    """台账记录数。现状是 {"version":…, "records":[…]}；也容忍裸 list。认不出返回 None。"""
    if isinstance(payload, list):
        return len(payload)
    if isinstance(payload, dict):
        for key in ("records", "items", "snapshots"):
            if isinstance(payload.get(key), list):
                return len(payload[key])
    return None


def build_plan(ledger: Path, tag: str | None = None) -> dict:
    """只算不写：返回目标备份名、sidecar 名、hash、记录数与 mtime。"""
    plan = {"ledger": str(ledger), "ok": False, "error": None, "mtime": None, "mtime_ns": None,
            "backup": None, "sidecar": None, "sha256": None, "records": None, "size": None}
    if not ledger.is_file():
        plan["error"] = f"台账不存在：{ledger}"
        return plan
    stat = ledger.stat()
    if stat.st_size == 0:
        plan["error"] = f"台账是空文件（0 字节）：{ledger}"
        return plan
    raw = ledger.read_bytes()
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        plan["error"] = f"台账不是可解析的 JSON（{type(exc).__name__}: {exc}）"
        return plan
    records = count_records(payload)
    if records is None:
        plan["error"] = "台账结构里认不出记录数组（records/items/snapshots 都没有 list）"
        return plan
    if tag is not None and not TAG_RE.match(tag):
        plan["error"] = f"tag 只允许字母数字下划线连字符：{tag!r}"
        return plan

    mtime = datetime.fromtimestamp(stat.st_mtime)
    name = f"{ledger.name}.bak-{mtime:%Y%m%d_%H%M%S}" + (f"_{tag}" if tag else "")
    bak = ledger.with_name(name)
    side = bak.with_name(bak.name + ".sha256")
    plan.update(ok=True, mtime=mtime.strftime("%Y-%m-%dT%H:%M:%S"), mtime_ns=stat.st_mtime_ns,
                backup=str(bak), sidecar=str(side), size=stat.st_size,
                sha256=hashlib.sha256(raw).hexdigest(), records=records)
    return plan


def latest_backup(ledger: Path) -> tuple[Path | None, int | None]:
    """同目录 ``<台账名>.bak-*`` 里按 **mtime** 取最新一份（sidecar 不算备份）。

    为什么按 mtime 而不是按名字：名字绑的是「台账版本时间」，历史手工备份的名字却是人手敲的
    （``..._0708_selfclean`` 实为 06:57 写），按名字排序会把「名字晚、实际更早」的那份当成更新。
    mtime 相同（同一版本写了两次）时按名字倒序，保证结果确定。
    """
    best_path, best_ns = None, None
    for p in ledger.parent.glob(ledger.name + ".bak-*"):
        if p.name.endswith(SIDECAR_SUFFIX) or not p.is_file():
            continue
        ns = p.stat().st_mtime_ns
        if best_ns is None or ns > best_ns or (ns == best_ns and p.name > best_path.name):
            best_path, best_ns = p, ns
    return best_path, best_ns


def _same_bytes(a: Path, b: Path) -> bool:
    try:
        if a.stat().st_size != b.stat().st_size:
            return False
        return a.read_bytes() == b.read_bytes()
    except OSError:
        return False


def should_backup(ledger: Path) -> dict:
    """「该不该备份」判据（q-562）：台账 mtime 比最新 ``.bak-*`` 新才 need=True。

    need=True  → 提示备份：no_backup（一份都没有）/ ledger_newer（台账更新）
    need=False → 不再提示：same_version（同刻=这版已备份）/ ledger_older（台账比备份旧，疑被旧版覆盖）
    ``identical_to_latest`` 只作提示（mtime 新但内容与最新备份逐字节相同，可能是 touch 或重写同内容）；
    判据仍是 mtime，不拿 hash 推翻它——名字=写入时刻这条契约要靠 mtime 才成立。
    """
    info = {"ledger": str(ledger), "ok": False, "error": None,
            "ledger_mtime": None, "ledger_mtime_ns": None,
            "latest_backup": None, "latest_backup_mtime": None, "latest_backup_mtime_ns": None,
            "delta_seconds": None, "need": False, "reason": None, "identical_to_latest": None}
    if not ledger.is_file():
        info["error"] = f"台账不存在：{ledger}"
        return info
    st = ledger.stat()
    info.update(ok=True, ledger_mtime_ns=st.st_mtime_ns,
                ledger_mtime=datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%dT%H:%M:%S"))
    bak, bak_ns = latest_backup(ledger)
    if bak is None:
        info.update(need=True, reason="no_backup")
        return info
    info.update(latest_backup=bak.name, latest_backup_mtime_ns=bak_ns,
                latest_backup_mtime=datetime.fromtimestamp(bak_ns / 1e9).strftime("%Y-%m-%dT%H:%M:%S"),
                delta_seconds=round((st.st_mtime_ns - bak_ns) / 1e9, 3),
                identical_to_latest=_same_bytes(ledger, bak))
    if st.st_mtime_ns > bak_ns:
        info.update(need=True, reason="ledger_newer")
    elif st.st_mtime_ns == bak_ns:
        info.update(need=False, reason="same_version")
    else:
        info.update(need=False, reason="ledger_older")
    return info


def describe_decision(info: dict) -> str:
    """一行人类可读：决定 + 理由 + 两边的 mtime 与差值。"""
    reason = info.get("reason") or "bad_ledger"
    text = REASON_TEXT.get(reason, reason)
    if info.get("error"):
        return f"台账不可用：{info['error']}"
    if info.get("latest_backup") is None:
        return f"{text}｜台账 mtime={info['ledger_mtime']}"
    delta = info.get("delta_seconds")
    extra = f"｜差值 {delta:+.3f}s" if delta is not None else ""
    if info.get("identical_to_latest"):
        extra += "｜内容与最新备份逐字节相同"
    return (f"{text}｜台账 mtime={info['ledger_mtime']}｜最新备份={info['latest_backup']}"
            f"（{info['latest_backup_mtime']}）{extra}")


def sidecar_text(plan: dict) -> str:
    """sidecar 只放两件事：台账 hash 与记录数（多了会变成第二份台账，审计反而更难对齐）。"""
    return f"sha256={plan['sha256']}\nrecords={plan['records']}\n"


def apply_plan(plan: dict, ledger: Path) -> tuple[int, str]:
    """真写：拒绝覆盖同名；写完回读校验 hash，并把备份的 mtime 对齐到台账版本时间。

    为什么要 utime：名字取的是**台账的** mtime（备份的是哪一版），而审计
    （`ledger_backup_audit.name_vs_mtime`）拿**备份自己的** mtime 比名字。不把两者对齐，
    刚写完的备份立刻会被判成 name_behind（台账 09:21 写、备份 14:2x 落盘），
    「名字=写入时刻」这条契约就断了。对齐后 name == 备份 mtime == 台账版本时间。
    """
    bak = Path(plan["backup"])
    side = Path(plan["sidecar"])
    if bak.exists() or side.exists():
        return RC_TARGET_EXISTS, f"目标已存在，拒绝覆盖：{bak.name}"
    raw = ledger.read_bytes()
    bak.write_bytes(raw)
    # 用 build_plan 那一份 stat 的 ns：名字与 utime 必须来自同一个快照，
    # 否则台账在 plan/apply 之间被改写时，名字指向旧版、mtime 却是新版。
    utime_ns = plan.get("mtime_ns")
    try:
        if utime_ns is not None:
            os.utime(bak, ns=(utime_ns, utime_ns))
        else:  # 老 Python 回退到秒级
            os.utime(bak, (ledger.stat().st_atime, ledger.stat().st_mtime))
    except OSError as exc:
        return 4, f"备份已写但 mtime 对齐失败（{type(exc).__name__}: {exc}），sidecar 未写"
    written = hashlib.sha256(bak.read_bytes()).hexdigest()
    if written != plan["sha256"]:
        return 4, f"写入后 hash 不一致（{written[:16]} != {plan['sha256'][:16]}），sidecar 未写"
    side.write_text(sidecar_text(plan), encoding="utf-8")
    return RC_OK, f"已备份 {len(raw)} 字节 + sidecar，mtime 对齐台账 {plan['mtime']}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="台账备份：.bak 取 mtime 命名 + sha256 sidecar + 该不该备份判据")
    ap.add_argument("--ledger", default=str(ROOT / DEFAULT_LEDGER))
    ap.add_argument("--tag", default=None, help="可选标签（字母数字下划线连字符）")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--apply", action="store_true",
                      help="真写盘；缺省 dry-run（只有需要备份才打印目标名）")
    mode.add_argument("--check", action="store_true",
                      help="只判该不该备份、不写盘：rc=0 需要备份｜rc=1 不需要（台账不可用 rc=2）")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    ledger = Path(args.ledger).resolve()
    plan = build_plan(ledger, args.tag)
    decision = should_backup(ledger) if plan["ok"] else {
        "ledger": str(ledger), "ok": False, "error": plan["error"], "need": False,
        "reason": "bad_ledger", "ledger_mtime": None, "latest_backup": None,
        "latest_backup_mtime": None, "delta_seconds": None, "identical_to_latest": None}

    if not plan["ok"]:
        print(f"ERROR {plan['error']}", file=sys.stderr)
        if args.json:
            print(json.dumps({"plan": plan, "decision": decision}, ensure_ascii=False, indent=2))
        return RC_BAD_LEDGER

    if args.check:
        if args.json:
            print(json.dumps({"plan": plan, "decision": decision}, ensure_ascii=False, indent=2))
        else:
            # 验收口径：--check 的 stdout 只有一个词 BACKUP/SKIP，细节走 stderr
            print("BACKUP" if decision["need"] else "SKIP")
            print(describe_decision(decision), file=sys.stderr)
        return RC_CHECK_NEEDED if decision["need"] else RC_CHECK_SKIPPED

    if not args.apply:
        if decision["need"]:
            print(Path(plan["backup"]).name)
            print(f"dry-run，未写任何文件（加 --apply 落盘）｜{describe_decision(decision)}"
                  f"｜records={plan['records']}｜sha256={plan['sha256'][:16]}…", file=sys.stderr)
        else:
            # 不该备份 → stdout 空（别让 $(...) 取到一个不会被创建的名字）
            print(f"{describe_decision(decision)}｜dry-run，未写任何文件", file=sys.stderr)
        if args.json:
            print(json.dumps({**plan, "applied": False, "rc": RC_OK,
                              "outcome": "dry-run", "decision": decision}, ensure_ascii=False, indent=2))
        return RC_OK

    rc, extra = apply_plan(plan, ledger)
    if not decision["need"]:
        extra += f"（注意：{describe_decision(decision)}；仍按显式 --apply 落盘）"
    if args.json:
        print(json.dumps({**plan, "applied": rc == RC_OK, "rc": rc,
                          "outcome": extra, "decision": decision}, ensure_ascii=False, indent=2))
    elif rc == RC_OK:
        print(Path(plan["backup"]).name)
        print(f"sidecar: {Path(plan['sidecar']).name}")
        print(extra)
    else:
        print(f"ERROR {Path(plan['backup']).name}｜{extra}", file=sys.stderr)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
