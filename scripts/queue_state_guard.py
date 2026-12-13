"""队列/状态文件解析体检：解析失败必须显式告警，不许静默当空（F-12 演练洞，q-640）。

为什么需要这一件：`ops/plan.py` 里读队列/槽位有五处，只有 `health`（plan.py:557）按
F-12 显式带 `queue_error`（verdict=ERROR、rc=2），另外四处**把解析失败当成空**：
`_dispatcher_side()`（plan.py:691-694）坏队列 → `{"items": []}`、
`refill_plan()`（plan.py:957-962）坏队列 → `{"items": []}`、
槽位两处（plan.py:74-77、714-716）坏槽位表 → 0 / 默认 8。
后果：queue.json 被截断时 health 报「可立即发放 0/9 LOW」（既不崩、也不是 ERROR），
收尾的人只会再拆一批新条目——供给重复推高一层，真正的故障被静默吞掉。

本脚本只做一件事：把状态文件逐个 JSON 解析一遍，坏了就点名，行列精确到字节偏移。
只读：不 import ops/queue.py、不改 queue.json、不加队列锁（文件坏了更不该覆盖它）。

退出码：0 全部可解析（缺失算「不存在」，不算损坏）/ 2 至少一个解析失败 / 1 参数错。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent

#: 默认体检面：队列/槽位/派工器状态是「坏了会静默当空」的三件（accept 口径），
#: 黑板与待办池一并看——它们坏了同样让 health / refill 的口径失真。
DEFAULT_TARGETS: list[tuple[str, str]] = [
    ("ops/queue.json", "队列"),
    ("ops/.dispatcher_slots.json", "槽位表"),
    ("ops/.dispatcher_state.json", "派工器状态"),
    ("ops/.collab_state.json", "黑板"),
    ("ops/backlog.json", "待办池"),
]

STATUS_OK = "ok"
STATUS_MISSING = "missing"
STATUS_CORRUPT = "corrupt"


def locate(doc: bytes, pos: int) -> tuple[int, int]:
    """字节偏移 → (行, 列)，都从 1 起。JSONDecodeError 只给偏移，人要看行列。"""
    pos = max(0, min(int(pos or 0), len(doc)))
    line = doc.count(b"\n", 0, pos) + 1
    last = doc.rfind(b"\n", 0, pos)
    col = pos + 1 if last < 0 else pos - last
    return line, col


def inspect_path(path: Path) -> dict:
    """单个文件的解析体检结果（纯读，不写盘）。"""
    row: dict = {"path": str(path), "name": path.name, "status": STATUS_OK,
                 "error": "", "line": 0, "column": 0, "bytes": 0}
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        row["status"] = STATUS_MISSING
        return row
    except OSError as exc:
        row.update(status=STATUS_CORRUPT, error=f"{type(exc).__name__}: {exc}")
        return row
    row["bytes"] = len(raw)
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        line, col = locate(raw, exc.start)
        row.update(status=STATUS_CORRUPT, line=line, column=col,
                   error=f"UnicodeDecodeError: {exc.reason}（不是合法 UTF-8，按损坏处理）")
        return row
    try:
        json.loads(text)
    except json.JSONDecodeError as exc:
        line, col = locate(raw, exc.pos)
        row.update(status=STATUS_CORRUPT, line=line, column=col,
                   error=f"JSONDecodeError: {exc.msg}")
    return row


def format_row(row: dict, label: str = "") -> str:
    tag = f"（{label}）" if label else ""
    if row["status"] == STATUS_OK:
        return f"OK      {row['path']}{tag} {row['bytes']}B"
    if row["status"] == STATUS_MISSING:
        return f"MISSING {row['path']}{tag} 文件不存在（不算损坏，跳过）"
    return (f"CORRUPT {row['path']}{tag} 第 {row['line']} 行第 {row['column']} 列｜"
            f"{row['error']}｜{row['bytes']}B")


def run(targets: list[tuple[Path, str]]) -> tuple[int, list[dict]]:
    rows = [inspect_path(p) for p, _ in targets]
    labels = [label for _, label in targets]
    for row, label in zip(rows, labels):
        print(format_row(row, label))
    bad = [r for r in rows if r["status"] == STATUS_CORRUPT]
    if bad:
        print(f"ALERT｜{len(bad)} 个状态文件解析失败：" + "、".join(r["path"] for r in bad))
        print("口径（F-12）：解析失败 ≠ 空队列。health 已显式判 ERROR；另四处"
              "（_dispatcher_side / refill_plan / 槽位 ×2）会把坏文件当空——"
              "先修文件，别据 health/refill 的数字拆新条目。")
        return 2, rows
    print("OK｜状态文件全部可解析（缺失的不算损坏）")
    return 0, rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="队列/状态文件解析体检（只读）")
    ap.add_argument("--path", action="append", default=None,
                    help="要体检的文件（可重复）；缺省用 ops 下五个状态文件")
    ap.add_argument("--root", default=str(ROOT), help="仓库根，默认本仓库")
    args = ap.parse_args(argv)
    root = Path(args.root)
    if args.path:
        targets = [(Path(p) if Path(p).is_absolute() else root / p, "") for p in args.path]
    else:
        targets = [(root / rel, label) for rel, label in DEFAULT_TARGETS]
    rc, _ = run(targets)
    return rc


if __name__ == "__main__":
    sys.exit(main())
