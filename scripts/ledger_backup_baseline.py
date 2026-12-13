"""scripts/ledger_backup_baseline.py — 台账历史备份的基线哈希清单（q-581，只读采样、append-only）

为什么需要它：
    ``scripts/ledger_backup_audit.py``（q-534/q-571）能判断一份 ``.bak-*`` 该 keep 还是 archive，
    但它每次都是"当下看一眼"：没有 sidecar 的历史手工备份，**改没改过没有任何跨时间的参照**。
    今天的 1784 字节和昨天的 1784 字节在审计眼里一样——除非有人记得原来的哈希。
    这份基线清单就是把"今天看见的字节"钉在纸上：之后任何一次改动，都能与清单里最早那条比出来。

    它回答的是：「这份备份从第一次被采样起，字节变过吗？」（drift）
    它**不**回答：「这份备份写出来之后、被采样之前，有没有人改过？」——那段空白只有 sidecar 能证。

文件头因此必须写死一句：
    **采样基线不等于写时认证。** 没有 ``<bak>.sha256`` 的备份，基线只能证明"采样那一刻是这样"，
    不能证明"写出那一刻是这样"。把两者混为一谈，就等于给不可信的字节发了一张可信证书。

判据（全部只读）：
    - 扫描 ``<ledger-dir>/*.bak-*``，跳过 ``.sha256`` sidecar（它不是备份，是另一份自证材料）。
    - 每个条目记：``name`` / ``sha256``（完整 64 位）/ ``size`` / ``mtime`` / ``records`` / ``sampled_at``。
      ``records`` 读不出时置 null 并记 ``records_state``，不因为结构坏就丢掉字节指纹。
    - **append-only**：同名 + 同 sha256 不追加；同名的 sha256 变了 → 追加一条并标 ``drift=true``，
      同时记下 ``prev_sha256``。清单只往后加，绝不回改历史条目。
    - 同名同 sha、只是 mtime 变了 → 不追加（内容没变），在当次 run 记录里计数。
    - 基线里有、目录里没有 → ``vanished``，单列并置退出码 2（备份消失要有人答：被删还是被挪走）。
    - 清单路径落在台账目录内 → 拒绝写出（只读红线，rc=2）。

用法（纯标准库，不导入 pipeline）：
    .venv/Scripts/python.exe scripts/ledger_backup_baseline.py            # 采样 + 核对，有变化才写
    .venv/Scripts/python.exe scripts/ledger_backup_baseline.py --json
    .venv/Scripts/python.exe scripts/ledger_backup_baseline.py --dry-run  # 只报将追加什么，不落盘
退出码：0 基线已就绪且无变化/已追加｜2 目录内没有 .bak、有备份消失、清单坏掉或路径越界
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
LEDGER_DIR = ROOT / "data" / "reports" / "forward_ledger"
MANIFEST = ROOT / "reports" / "ledger_backup_baseline_2026.json"
SIDECAR_SUFFIX = ".sha256"
SCHEMA = "ledger_backup_baseline/v1"

#: 文件头必须带这句话。它不是免责声明，是这份清单**能力边界**的说明书：
#: 基线证明"采样时刻的字节"，sidecar 才证明"写出时刻的字节"，两者不能互相顶替。
DISCLAIMER = (
    "采样基线不等于写时认证：本清单只断言「采样那一刻这些字节是这样」，"
    "不能证明备份写出后、首次采样前没有被改过；能自证的只有与 <bak>.sha256 记录一致的备份。"
)


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def records_of(data: bytes) -> tuple[int | None, str]:
    """返回 (行数, 状态)。状态：ok / not_json / no_records_list。

    读不出行数不阻断采样：字节指纹（sha256）仍然有效，只是"这份备份里到底几行"暂时答不上。
    """
    try:
        payload = json.loads(data.decode("utf-8"))
    except Exception:  # noqa: BLE001 — 编码坏/JSON 坏都算读不出
        return None, "not_json"
    if isinstance(payload, list):
        recs = payload
    elif isinstance(payload, dict):
        recs = payload.get("records")
    else:
        return None, "no_records_list"
    if not isinstance(recs, list):
        return None, "no_records_list"
    return len(recs), "ok"


def display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def sample_one(path: Path, sampled_at: str) -> dict:
    """只读采样一份备份：一次 read_bytes 定 sha 与 size，stat 定 mtime。"""
    data = path.read_bytes()
    st = path.stat()
    records, records_state = records_of(data)
    return {
        "name": path.name,
        "path": display_path(path),
        "sha256": hashlib.sha256(data).hexdigest(),
        "size": len(data),
        "mtime": datetime.fromtimestamp(st.st_mtime).isoformat(timespec="seconds"),
        "records": records,
        "records_state": records_state,
        "sampled_at": sampled_at,
        "drift": False,
    }


def scan(ledger_dir: Path, sampled_at: str) -> list[dict]:
    """按名字排序采样；sidecar 不是备份，显式排除（它和 .bak 同前缀，很容易被通配捞进来）。"""
    if not ledger_dir.is_dir():
        return []
    out = []
    for p in sorted(ledger_dir.glob("*.bak-*")):
        if not p.is_file() or p.name.endswith(SIDECAR_SUFFIX):
            continue
        out.append(sample_one(p, sampled_at))
    return out


def last_by_name(entries: list[dict]) -> dict[str, dict]:
    latest: dict[str, dict] = {}
    for e in entries:
        latest[e.get("name", "")] = e
    return latest


def load_manifest(path: Path) -> tuple[dict | None, str]:
    """返回 (manifest, error)。error 非空表示清单在但不可用 → 绝不覆盖（那是证据）。"""
    if not path.exists():
        return None, ""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        return None, f"unreadable: {type(exc).__name__}"
    if not isinstance(payload, dict):
        return None, "unreadable: not an object"
    if not isinstance(payload.get("entries"), list):
        return None, "unreadable: entries is not a list"
    return payload, ""


def plan_update(existing: dict | None, sampled: list[dict], sampled_at: str) -> dict:
    """比对基线，算出本次要追加的条目与 run 记录。只读输入，不改入参。"""
    entries = list(existing.get("entries", [])) if existing else []
    latest = last_by_name(entries)
    new_entries: list[dict] = []
    unchanged = 0
    mtime_only: list[str] = []
    drift: list[str] = []
    for s in sampled:
        prev = latest.get(s["name"])
        if prev is None:
            new_entries.append(dict(s))
            continue
        if prev.get("sha256") != s["sha256"]:
            entry = dict(s)
            entry["drift"] = True
            entry["prev_sha256"] = prev.get("sha256")
            new_entries.append(entry)
            drift.append(f"{s['name']}（{(prev.get('sha256') or '')[:16]}… → {s['sha256'][:16]}…）")
        else:
            unchanged += 1
            if prev.get("mtime") != s["mtime"]:
                mtime_only.append(s["name"])
    vanished = sorted(n for n in latest if n not in {s["name"] for s in sampled})
    run = {
        "sampled_at": sampled_at,
        "scanned": len(sampled),
        "appended": len(new_entries),
        "unchanged": unchanged,
        "drift": drift,
        "mtime_only": mtime_only,
        "vanished": vanished,
    }
    return {"new_entries": new_entries, "run": run, "vanished": vanished, "drift": drift}


def build_manifest(existing: dict | None, plan: dict, ledger_dir: Path, sampled_at: str) -> dict:
    if existing:
        entries = list(existing.get("entries", [])) + plan["new_entries"]
        runs = list(existing.get("runs", [])) + [plan["run"]]
        created_at = existing.get("created_at") or sampled_at
        schema = existing.get("schema") or SCHEMA
    else:
        entries = list(plan["new_entries"])
        runs = [plan["run"]]
        created_at = sampled_at
        schema = SCHEMA
    return {
        "schema": schema,
        "disclaimer": DISCLAIMER,
        "ledger_dir": display_path(ledger_dir),
        "created_at": created_at,
        "updated_at": sampled_at,
        "entries": entries,
        "runs": runs,
    }


def write_manifest(path: Path, manifest: dict) -> None:
    """先写临时文件再 os.replace：另一路并发读到一半的清单不该出现。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp-{os.getpid()}")
    tmp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def run(ledger_dir: Path, manifest_path: Path, dry_run: bool = False) -> dict:
    sampled_at = now_iso()
    ledger_dir = ledger_dir.resolve()
    manifest_path = manifest_path.resolve()
    # 只读红线：清单不能落进台账目录（那里只该有台账与备份），也不能指着某份 .bak
    if manifest_path.parent == ledger_dir:
        return {
            "sampled_at": sampled_at, "exit_code": 2, "status": "refused",
            "error": f"拒绝写出：清单路径 {manifest_path} 在台账目录内",
            "scanned": 0, "appended": 0, "unchanged": 0, "drift": [], "vanished": [],
        }
    existing, err = load_manifest(manifest_path)
    if err:
        return {
            "sampled_at": sampled_at, "exit_code": 2, "status": "manifest_broken",
            "error": f"清单存在但不可用（{err}），不覆盖：先人看",
            "scanned": 0, "appended": 0, "unchanged": 0, "drift": [], "vanished": [],
        }
    sampled = scan(ledger_dir, sampled_at)
    # 没有备份分两种：从来没有基线（没东西可钉，rc=2）／基线在但备份全没了（vanished，rc=2）。
    # 后者绝不能退化成"目录是空的"——那会把「有人删了备份」写成「这里本来就什么都没有」。
    if not sampled and existing is None:
        return {
            "sampled_at": sampled_at, "exit_code": 2, "status": "no_backups",
            "error": f"{display_path(ledger_dir)} 下没有 *.bak-* 备份，没有可钉住的字节",
            "scanned": 0, "appended": 0, "unchanged": 0, "drift": [], "vanished": [],
        }
    plan = plan_update(existing, sampled, sampled_at)
    wrote = bool(plan["new_entries"]) or bool(plan["vanished"]) or existing is None
    status = "created" if existing is None else ("appended" if plan["new_entries"] else "unchanged")
    if plan["vanished"] and not plan["new_entries"]:
        status = "vanished"
    if wrote and not dry_run:
        write_manifest(manifest_path, build_manifest(existing, plan, ledger_dir, sampled_at))
    exit_code = 2 if plan["vanished"] else 0
    return {
        "sampled_at": sampled_at,
        "exit_code": exit_code,
        "status": status,
        "error": "",
        "manifest": display_path(manifest_path),
        "wrote": wrote and not dry_run,
        "dry_run": dry_run,
        "scanned": len(sampled),
        "appended": len(plan["new_entries"]),
        "unchanged": plan["run"]["unchanged"],
        "drift": plan["drift"],
        "mtime_only": plan["run"]["mtime_only"],
        "vanished": plan["vanished"],
        "entries_total": (len(existing.get("entries", [])) if existing else 0) + len(plan["new_entries"]),
        "files": [
            {"name": s["name"], "sha256": s["sha256"], "size": s["size"],
             "records": s["records"], "records_state": s["records_state"]}
            for s in sampled
        ],
    }


def render_text(result: dict) -> str:
    lines = [f"台账备份基线采样｜{result.get('sampled_at')}｜{result['status']}"]
    if result["error"]:
        lines.append(f"  {result['error']}")
    if result.get("files"):
        lines.append(f"清单：{result['manifest']}（条目累计 {result['entries_total']}｜本次追加 {result['appended']}）")
        lines.append(f"扫描 {result['scanned']} 份备份，其中字节未变 {result['unchanged']} 份")
        for f in result["files"]:
            rec = f["records"] if f["records"] is not None else f"读不出({f['records_state']})"
            lines.append(f"  {f['name']}｜sha256 {f['sha256'][:16]}…｜{f['size']}B｜records {rec}")
    for d in result.get("drift", []):
        lines.append(f"  DRIFT {d}")
    for n in result.get("mtime_only", []):
        lines.append(f"  mtime 变但内容未变：{n}")
    if result.get("vanished"):
        lines.append("  基线里有、现在没了（要有人答）：" + "、".join(result["vanished"]))
    if result.get("dry_run"):
        lines.append("  --dry-run：没有落盘")
    lines.append(f"退出码 {result['exit_code']}（0=基线就绪｜2=没有备份/备份消失/清单不可用/路径越界）")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="台账 .bak-* 备份基线哈希清单（只读采样、append-only）")
    ap.add_argument("--ledger-dir", type=Path, default=LEDGER_DIR)
    ap.add_argument("--manifest", type=Path, default=MANIFEST)
    ap.add_argument("--dry-run", action="store_true", help="只报将追加什么，不写清单")
    ap.add_argument("--json", action="store_true", help="输出 JSON")
    args = ap.parse_args(argv)

    result = run(args.ledger_dir, args.manifest, dry_run=args.dry_run)
    print(json.dumps(result, ensure_ascii=False, indent=2) if args.json else render_text(result))
    return result["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
