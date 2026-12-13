"""空声明（files 未声明）在跑任务到底挡了多少人：一条命令出账（q-645）。

背景：2026-12-07 17:03~17:10 多路认领（q-638 / q-640 / q-641 / q-451 …）连续 rc=6
`file_conflict BUSY q-483`，而 q-483 当时没声明 files——一条空声明按「全仓独占」把整池
候选挡死，当天多路只能走 next 回落。修法（`ops/queue.py::_conflict`）17:25 已落地为
「在跑侧未声明不独占 + 无声明并发上限兜底」；本脚本只做**只读审计**，回答两件事：

1. 现在还有多少 in_progress 任务的 files 为空（下一条候选会不会被它挡）；
2. journal 里同一拦截方在一段时间内拒了多少路、拒了谁——「一条挡住一片」就是空声明
   独占的指纹（队列状态是事后快照，拦截方后来补写 files 也查得出来）。

只读：不写队列、不写黑板、不进 journal。`--since` 限定 journal 时间下界（默认空=全量）。

    python scripts/undeclared_files_audit.py --since 2026-12-07T16:00
    python scripts/undeclared_files_audit.py --since 2026-12-07T16:00 --json
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
QUEUE = ROOT / "ops" / "queue.json"
JOURNAL = ROOT / "data" / "logs" / "journal.jsonl"

#: detail 会把整句 message 再抄一遍（`reason=... BUSY q-483｜NOT_CLAIMABLE:...`），
#: 只认紧跟在 BUSY 后面的任务号，别再按空格切——那样会切出 `q-483｜NOT_CLAIMABLE:...`。
BLOCKER_RE = re.compile(r"file_conflict BUSY (q-\d+)")


def load_journal(path: Path) -> list[dict]:
    """逐行读 journal；损坏行跳过（循环日志有表头/半行，不能因此整份审计失败）。"""
    rows: list[dict] = []
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            rows.append(obj)
    return rows


def blocker_of(detail: str) -> str:
    """从 `... file_conflict BUSY q-483 标题...` 里取拦截方任务号；取不到返回空串。"""
    m = BLOCKER_RE.search(detail or "")
    return m.group(1) if m else ""


def audit(queue_path: Path, journal_path: Path, since: str = "") -> dict:
    data = json.loads(queue_path.read_text(encoding="utf-8")) if queue_path.exists() else {}
    items = data.get("items") or []
    by_id = {str(i.get("id") or ""): i for i in items}

    running = [i for i in items if str(i.get("status") or "") == "in_progress"]
    running_empty = [str(i.get("id") or "") for i in running if not (i.get("files") or [])]

    blockers: dict[str, dict] = {}
    for row in load_journal(journal_path):
        ts = str(row.get("ts") or "")
        if since and ts < since:
            continue
        blocker = blocker_of(str(row.get("detail") or ""))
        if not blocker:
            continue
        b = blockers.setdefault(blocker, {
            "count": 0, "actors": [], "targets": [], "first": ts, "last": ts,
            "files_now": list((by_id.get(blocker) or {}).get("files") or []),
        })
        b["count"] += 1
        b["first"] = min(b["first"], ts)
        b["last"] = max(b["last"], ts)
        actor = str(row.get("actor") or "")
        if actor and actor not in b["actors"]:
            b["actors"].append(actor)
        target = str(row.get("target") or row.get("task") or "")
        if target and target not in b["targets"]:
            b["targets"].append(target)

    total = sum(b["count"] for b in blockers.values())
    return {
        "since": since or "(all)",
        "queue": str(queue_path),
        "journal": str(journal_path),
        "running": len(running),
        "running_empty_files": running_empty,
        "conflict_refusals": total,
        "blockers": blockers,
    }


def render(res: dict) -> str:
    lines = [f"审计窗口：{res['since']}",
             f"在跑 {res['running']} 条，files 为空 {len(res['running_empty_files'])} 条"
             + (f"：{'、'.join(res['running_empty_files'])}" if res["running_empty_files"] else ""),
             f"journal 文件冲突拒领 {res['conflict_refusals']} 条，按拦截方分组："]
    if not res["blockers"]:
        lines.append("  （窗口内没有 file_conflict 拒领）")
    for bid, b in sorted(res["blockers"].items(), key=lambda kv: -kv[1]["count"]):
        files = "、".join(b["files_now"][:3]) + ("…" if len(b["files_now"]) > 3 else "")
        lines.append(
            f"  BUSY {bid}｜拒 {b['count']} 次｜{len(b['actors'])} 路："
            f"{'、'.join(sorted(b['actors'])[:5])}｜{b['first'][:16]}→{b['last'][:16]}｜"
            f"当前 files：{files or '空（未声明）'}"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="空声明在跑任务的挡人审计（只读）")
    ap.add_argument("--queue", default=str(QUEUE))
    ap.add_argument("--journal", default=str(JOURNAL))
    ap.add_argument("--since", default="")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    res = audit(Path(args.queue), Path(args.journal), args.since)
    print(json.dumps(res, ensure_ascii=False, indent=2) if args.json else render(res))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
