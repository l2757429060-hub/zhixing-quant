"""五条同题首条快照验收的 accept 差异表 + 今晚最小命令集（q-631，只读）

22:30 之后会有 6 条 backlog 同时解锁（b-023/b-035/b-059/b-097/b-331/b-374），
如果一条条按 accept 跑，同一份台账要被读五六遍，还可能因为口径不同互相判红。
本脚本把每条 accept 拆成三类——**要跑的命令 / 要核的字段 / 要产出的报告**——
再给出「重合项 vs 独有项」矩阵和贪心最小命令集。

只读：不改 backlog 条目、不改 not_before、不写台账、不落任何业务产物。

用法::

    .venv\\Scripts\\python.exe research/first_snapshot_task_merge.py
    .venv\\Scripts\\python.exe research/first_snapshot_task_merge.py --json
    .venv\\Scripts\\python.exe research/first_snapshot_task_merge.py --write reports/x.md
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Iterable, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

BACKLOG = ROOT / "ops" / "backlog.json"
TARGET_IDS = ("b-023", "b-035", "b-059", "b-097", "b-331", "b-374")
DEFAULT_MD = ROOT / "reports" / "first_snapshot_task_merge_2026.md"

#: 字段关键词 → 规范键。一个子句可命中多个键（例如「因子版本、top30 名单、成本假设」）。
FIELD_RULES: dict[str, tuple[str, ...]] = {
    "trade_date": ("trade_date",),
    "predicted_at": ("predicted_at",),
    "backfill": ("backfill",),
    "is_forward": ("is_forward",),
    "fields_contract": ("字段契约", "字段完整性", "字段"),
    "picks": ("名单", "picks", "top30"),
    "weights": ("权重",),
    "prices": ("价格基准", "价格"),
    "cost": ("成本假设",),
    "factor_version": ("因子版本",),
    "count": ("条数", "记录条数", "记录数", "计数"),
    "archive": ("归档",),
    "continuity": ("连续性", "断更"),
}

#: 今晚候选命令：覆盖哪些字段（只登记**在盘上存在**的脚本，不存在的标 missing）。
COMMAND_CATALOG: tuple[dict[str, Any], ...] = (
    {
        "id": "gate",
        "cmd": ".venv\\Scripts\\python.exe scripts/first_snapshot_gate.py --date 2026-12-07 --json",
        "script": "scripts/first_snapshot_gate.py",
        "covers": {"trade_date", "predicted_at", "backfill", "picks", "archive",
                   "fields_contract", "cost", "factor_version", "is_forward"},
        "why": "三闸逐行 + 签字门五项投影 + incidents；非 PASS 自动留痕",
    },
    {
        "id": "ledger",
        "cmd": ".venv\\Scripts\\python.exe ops/check_ledger.py",
        "script": "ops/check_ledger.py",
        "covers": {"trade_date", "predicted_at", "backfill", "is_forward", "fields_contract"},
        "why": "b-035 点名的台账总检",
    },
    {
        "id": "chain",
        "cmd": ".venv\\Scripts\\python.exe scripts/check_forward_chain.py --record",
        "script": "scripts/check_forward_chain.py",
        "covers": {"count", "archive", "continuity"},
        "why": "b-097 点名的链/计数/归档在场",
    },
    {
        "id": "continuity",
        "cmd": ".venv\\Scripts\\python.exe scripts/forward_continuity.py --write",
        "script": "scripts/forward_continuity.py",
        "covers": {"continuity", "count"},
        "why": "b-097 的逐日连续性落盘",
    },
    {
        "id": "pickdiff",
        "cmd": ".venv\\Scripts\\python.exe scripts/forward_pick_diff.py --latest",
        "script": "scripts/forward_pick_diff.py",
        "covers": {"picks"},
        "why": "记录↔源归档名单/分数逐位（q-615）",
    },
    {
        "id": "seldiff",
        "cmd": ".venv\\Scripts\\python.exe scripts/selection_vs_snapshot_diff.py --date 2026-12-07",
        "script": "scripts/selection_vs_snapshot_diff.py",
        "covers": {"picks", "weights", "prices"},
        "why": "b-374 的 selection↔snapshot 名单/权重/价格（q-625，若 22:30 前就绪）",
    },
)

_REPORT_RE = re.compile(r"reports/[\w./-]+\.md")
_SCRIPT_RE = re.compile(r"(?:ops|scripts|research)/[\w./-]+\.py")


def extract_fields(text: str) -> set[str]:
    """子句 → 规范字段键（纯函数）。"""
    return {key for key, words in FIELD_RULES.items() if any(w in text for w in words)}


def extract_reports(text: str) -> list[str]:
    return _REPORT_RE.findall(text)


def extract_commands(text: str) -> list[str]:
    """accept 里点名的脚本路径（只认 ops/scripts/research 下的 .py）。"""
    return _SCRIPT_RE.findall(text)


def predicted_at_direction(text: str) -> str | None:
    """clause 对 predicted_at 的时间方向：before / after / same_day；无关返回 None。"""
    if "predicted_at" not in text:
        return None
    # 先认「之后/晚于」：b-059 的写法是「落在当日 22:30 之后（早于则判 FAIL）」，
    # 「早于」在那里是判红条件，不是主方向。
    if "之后" in text or "晚于" in text:
        return "after"
    if "早于" in text:
        return "before"
    return "same_day"


def classify(accept: Sequence[str]) -> dict[str, Any]:
    """一条 backlog 的 accept → 命令 / 字段 / 报告三类（纯函数）。"""
    commands: list[str] = []
    reports: list[str] = []
    fields: set[str] = set()
    directions: dict[str, str] = {}
    for clause in accept:
        commands.extend(extract_commands(clause))
        reports.extend(extract_reports(clause))
        fields |= extract_fields(clause)
        direction = predicted_at_direction(clause)
        if direction:
            directions.setdefault(direction, clause[:40])
    return {
        "commands": sorted(set(commands)),
        "reports": sorted(set(reports)),
        "fields": sorted(fields),
        "predicted_at_directions": directions,
    }


def build_matrix(items: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """六条条目 → 逐条分类 + 重合/独有字段 + predicted_at 方向冲突（纯函数）。"""
    rows = []
    field_counts: dict[str, list[str]] = {}
    direction_rows: list[dict[str, Any]] = []
    for item in items:
        classified = classify(item.get("accept") or [])
        rows.append({"id": item.get("id"), "title": item.get("title"),
                     "not_before": item.get("not_before"), **classified})
        for field in classified["fields"]:
            field_counts.setdefault(field, []).append(item.get("id"))
        if classified["predicted_at_directions"]:
            direction_rows.append({"id": item.get("id"),
                                   "directions": classified["predicted_at_directions"]})
    shared = {f: ids for f, ids in field_counts.items() if len(ids) >= 2}
    unique = {f: ids[0] for f, ids in field_counts.items() if len(ids) == 1}
    all_directions = {d for row in direction_rows for d in row["directions"]}
    conflict = "before" in all_directions and "after" in all_directions
    return {
        "rows": rows,
        "shared_fields": dict(sorted(shared.items(), key=lambda kv: -len(kv[1]))),
        "unique_fields": dict(sorted(unique.items())),
        "predicted_at_directions": direction_rows,
        "predicted_at_conflict": conflict,
    }


def minimal_commands(
    required: set[str], catalog: Sequence[dict[str, Any]] = COMMAND_CATALOG, limit: int = 3,
) -> dict[str, Any]:
    """贪心集合覆盖（纯函数）：先挑新覆盖字段最多的命令，平局按 catalog 顺序。

    只登记盘上存在的脚本；不存在但仍被需要的字段单列 ``missing_scripts``。
    """
    available = [c for c in catalog if (ROOT / c["script"]).is_file()]
    missing = [c for c in catalog if not (ROOT / c["script"]).is_file()]
    chosen: list[dict[str, Any]] = []
    covered: set[str] = set()
    while len(chosen) < limit:
        best = None
        best_gain = 0
        for cmd in available:
            if cmd in chosen:
                continue
            gain = len((set(cmd["covers"]) & required) - covered)
            if gain > best_gain:
                best, best_gain = cmd, gain
        if best is None:
            break
        chosen.append(best)
        covered |= set(best["covers"]) & required
    return {
        "commands": [{"id": c["id"], "cmd": c["cmd"], "covers": sorted(set(c["covers"]) & required),
                      "why": c["why"]} for c in chosen],
        "covered": sorted(covered),
        "uncovered": sorted(required - covered),
        "missing_scripts": [{"id": c["id"], "script": c["script"], "covers": sorted(c["covers"])}
                            for c in missing],
    }


def load_items(path: Path | str = BACKLOG, ids: Sequence[str] = TARGET_IDS) -> list[dict[str, Any]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    items = data if isinstance(data, list) else data.get("items", [])
    return [it for it in items if it.get("id") in set(ids)]


def analyse(items: Sequence[dict[str, Any]]) -> dict[str, Any]:
    matrix = build_matrix(items)
    required = set(matrix["shared_fields"]) | set(matrix["unique_fields"])
    return {**matrix, "required_fields": sorted(required),
            "minimal": minimal_commands(required)}


def _format(result: dict[str, Any]) -> str:
    lines = ["| 条目 | not_before | 要核的字段 | 点名的命令 | 要产出的报告 |",
             "|---|---|---|---|---|"]
    for row in result["rows"]:
        lines.append(f"| {row['id']} | {row['not_before']} | {'/'.join(row['fields']) or '—'} "
                     f"| {'/'.join(row['commands']) or '—'} | {'/'.join(row['reports']) or '—'} |")
    lines.append("")
    lines.append("重合字段：" + "、".join(f"{f}({len(ids)})" for f, ids in result["shared_fields"].items()))
    lines.append("独有字段：" + "、".join(f"{f}→{i}" for f, i in result["unique_fields"].items()))
    if result["predicted_at_conflict"]:
        lines.append("CONFLICT predicted_at 方向不一致：")
        for row in result["predicted_at_directions"]:
            lines.append(f"  {row['id']}: {row['directions']}")
    lines.append("")
    lines.append(f"最小命令集（≤3）：")
    for cmd in result["minimal"]["commands"]:
        lines.append(f"  {cmd['cmd']}  → {','.join(cmd['covers'])}")
    if result["minimal"]["uncovered"]:
        lines.append("未覆盖字段：" + "、".join(result["minimal"]["uncovered"]))
    if result["minimal"]["missing_scripts"]:
        lines.append("未在盘上：" + "、".join(m["script"] for m in result["minimal"]["missing_scripts"]))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="五条同题首条快照验收差异表（只读）")
    parser.add_argument("--backlog", default=str(BACKLOG))
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--write", default=None, help="把表格写到指定 md（只写这一份）")
    args = parser.parse_args(argv)
    items = load_items(Path(args.backlog))
    if not items:
        print("NOT_FOUND 目标条目不在 backlog 里")
        return 2
    result = analyse(items)
    text = json.dumps(result, ensure_ascii=False, indent=2) if args.json else _format(result)
    print(text)
    if args.write:
        target = Path(args.write)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
