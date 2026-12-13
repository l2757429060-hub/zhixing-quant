"""逐 tick 决策归口（2026-12-07 用户要求）。

用户原话：「每次运维统计每个 tick 需要我做决定的事，以及需要你自动帮我做决策的事」。

所以每一轮值班必须把「活」分成两类摆出来，不能混在一起报：

- **A 需人拍板**：碰 `strategy/` 生产代码、生产参数、实盘、花钱、删历史数据，
  或任务/积压里已经写明「等拍板 / 需人看 / 请示 / 待定」，或 backlog `status=blocked`。
  值班只负责把问题、选项、代价写清楚，不替用户选。
- **B 我自动拍**：运维改进、测试、文档、报告、研究、补位、排期、口径修正。
  依据是用户 2026-12-07 明确给的授权：「运维改进类改动无需事前确认，直接自动落地」。
  这类要报的是「决定了什么 + 依据 + 实际结果」，不是「要不要做」。

## 台账口径（2026-12-07 起）

「需你拍板（N）」的 **N 以 `ops/decision_ledger.py` 台账为准**（`tally()["open_a"]`），
tick_triage / patrol / dispatcher --status 三处读同一份台账，保证数字一致；
台账模块缺失或读失败时降级为本地关键词分类计数，归口失败不能拖垮值班。
`decision_ledger.tally_line()` 那一行（`决策：待你 n（有数据 r｜取证中 s｜无需AB u）｜我自动 k｜漏账 m`）
在输出头部一并打印。

用法::

    python ops/tick_triage.py            # 人读表格
    python ops/tick_triage.py --json     # 给上游拼装
    python ops/tick_triage.py --status in_progress   # 只看在跑的 tick
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
QUEUE = PROJECT_ROOT / "ops" / "queue.json"
BACKLOG = PROJECT_ROOT / "ops" / "backlog.json"

# 一旦命中就必须用户拍板：这些都是值班无权自决的
NEED_USER = (
    "等拍板", "需拍板", "待拍板", "请示", "需人看", "需要用户", "等用户",
    "实盘", "生产参数", "生产代码", "删历史", "清历史", "花钱", "充值", "付费",
    "策略参数", "调参", "改策略",
)
# 这些是「约束」不是「动作」，先剥掉再匹配，否则「不许删历史」「真实盘口」会误报成需拍板
NEGATED = (
    "不许删历史", "不删历史", "别删历史", "勿删历史", "禁止删历史", "不动历史",
    "不碰实盘", "别碰实盘", "不动实盘", "禁止实盘", "不花钱", "无需充值",
    # 2026-12-07 11:20：accept 里写「不改策略与默认」的研究任务被当 A 类误报
    # （q-434/q-435），害 patrol 每小时 rc=2、抬出两条假「需你拍板」。
    # 否定式是约束不是动作，必须先剥掉再匹配。长串在前，避免只剥到半句。
    "不改生产代码", "不改生产参数", "不动生产代码", "不动生产参数",
    "不改策略", "不动策略", "不碰策略", "不改默认", "不动默认", "不改生产", "不动生产",
)
# 明确属于「运维自身」的活：免确认，直接干
AUTO = (
    "运维", "口径", "单测", "测试", "文档", "报告", "对账", "审计", "补位",
    "排期", "refill", "SOP", "日志", "监控", "告警", "限流", "回收", "修复",
    "蒸馏", "夜训", "预检", "体检", "看板",
)
SAFE_PREFIX = ("ops/", "tests/", "reports/", "research/", "scripts/", "docs/")
RISKY_PREFIX = ("strategy/",)


def _text(item: dict[str, Any]) -> str:
    parts = [str(item.get("title") or ""), str(item.get("note") or "")]
    parts.extend(str(a) for a in (item.get("accept") or []))
    text = " ".join(parts)
    for neg in NEGATED:
        text = text.replace(neg, "")
    # 「真实盘口」里的「实盘」不是实盘交易
    return text.replace("真实盘", "真实市")


def classify(item: dict[str, Any], *, backlog: bool = False) -> tuple[str, str]:
    """返回 (归口, 依据)。归口只有 A/B 两种，没有第三类。"""
    text = _text(item)
    files = [str(f) for f in (item.get("files") or [])]

    if backlog and str(item.get("status") or "") == "blocked":
        return "A", "积压里已标 blocked，等你拍板"

    hit = next((k for k in NEED_USER if k in text), "")
    if hit:
        return "A", f"命中「{hit}」"

    risky = next((f for f in files if f.startswith(RISKY_PREFIX)), "")
    if risky:
        return "A", f"要动生产策略文件 {risky}"

    for k in AUTO:
        if k in text:
            return "B", f"运维改进「{k}」，免确认"

    safe = [f for f in files if f.startswith(SAFE_PREFIX)]
    if files and len(safe) == len(files):
        return "B", "只碰 " + "/".join(sorted({f.split("/")[0] for f in safe}))

    return "B", "无风险关键词、不碰生产文件（保守自动）"


def collect(statuses: tuple[str, ...] = ("in_progress", "pending")) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if QUEUE.exists():
        q = json.loads(QUEUE.read_text(encoding="utf-8"))
        for it in q.get("items", []):
            if str(it.get("status")) in statuses:
                cls, why = classify(it)
                rows.append({
                    "kind": "tick", "id": it.get("id"), "status": it.get("status"),
                    "priority": it.get("priority"), "title": it.get("title"),
                    "cls": cls, "why": why,
                    "claimed_by": it.get("claimed_by"), "note": it.get("note") or "",
                })
    if BACKLOG.exists():
        b = json.loads(BACKLOG.read_text(encoding="utf-8"))
        for it in b.get("items", []):
            if str(it.get("status")) in ("blocked", "open"):
                cls, why = classify(it, backlog=True)
                rows.append({
                    "kind": "backlog", "id": it.get("id"), "status": it.get("status"),
                    "priority": it.get("priority"), "title": it.get("title"),
                    "cls": cls, "why": why, "claimed_by": "", "note": it.get("note") or "",
                })
    return rows


def _ledger() -> tuple[dict[str, Any] | None, str | None, list[dict[str, Any]]]:
    """读决策台账；任何异常都降级返回 (None, None, [])，不把调用方搞崩。"""
    try:
        from decision_ledger import load_records, tally, tally_line
        recs = [r for r in load_records()
                if str(r.get("cls") or "").upper() == "A" and str(r.get("status") or "") == "open"]
        return tally(), tally_line(), recs
    except Exception:  # noqa: BLE001 — 台账缺失/坏行时退回本地分类口径
        return None, None, []


def render(rows: list[dict[str, Any]], now: datetime | None = None,
           ledger: dict[str, Any] | None = None,
           tally_line_str: str | None = None,
           ledger_a: list[dict[str, Any]] | None = None) -> str:
    now = now or datetime.now()
    a = [r for r in rows if r["cls"] == "A"]
    b = [r for r in rows if r["cls"] == "B"]
    running = [r for r in rows if r["status"] == "in_progress"]
    # 头部「需你拍板（N）」以台账 open_a 为准；台账不可用时退回本地分类计数。
    n_a = int(ledger["open_a"]) if ledger is not None else len(a)
    out = [f"逐 tick 决策归口｜{now:%Y-%m-%d %H:%M}｜在跑 {len(running)}｜待办 {len(rows) - len(running)}"]
    if tally_line_str:
        out.append(tally_line_str)
    out.append("")
    out.append(f"需你拍板（{n_a}）")
    # 台账里有 A 就必须逐条列出来——只报数字不列条目，等于又回到「知道有 3 条但不知道是哪 3 条」。
    # 队列行里的 A 类只是本地分类，台账才是唯一事实源；两者并集去重后展示。
    shown: set[str] = set()
    for rec in (ledger_a or []):
        rid = str(rec.get("id") or "")
        shown.add(rid)
        out.append(f"  {rid} {rec.get('title')}")
        why = str(rec.get("why") or "")
        deadline = str(rec.get("deadline") or "")
        out.append(f"      依据：{why[:120]}" + (f"｜建议不晚于 {deadline}" if deadline else ""))
    for r in a:
        if str(r["id"]) in shown:
            continue
        out.append(f"  {r['id']} {r['title']}")
        out.append(f"      依据：{r['why']}")
    if n_a == 0 and not a:
        out.append("  （无——本小时没有需要你决定的事）")
    out.append("")
    out.append(f"我自动拍（{len(b)}）")
    if not b:
        out.append("  （无）")
    for r in b:
        tag = "在跑" if r["status"] == "in_progress" else "排队"
        out.append(f"  {r['id']} [{tag}] {r['title']}")
        out.append(f"      依据：{r['why']}")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="逐 tick 决策归口：需人拍板 vs 自动拍板")
    ap.add_argument("--json", action="store_true", help="输出 JSON")
    ap.add_argument("--status", default="in_progress,pending", help="逗号分隔，如 in_progress")
    args = ap.parse_args(argv)

    statuses = tuple(s.strip() for s in args.status.split(",") if s.strip())
    rows = collect(statuses)
    # 每个 tick 都把「本轮要拍板/已自动拍」落一行到 data/decisions/ticks.jsonl
    # （用户 2026-12-07：每个 tick 需要做决策的内容必须统计记录；记账失败不影响输出）
    try:
        import decision_tick as _dt  # sibling，OPS 已在 sys.path
        _dt.snapshot(rows)
    except Exception:  # noqa: BLE001
        pass
    if args.json:
        print(json.dumps(rows, ensure_ascii=False, indent=1))
        return 0
    ledger, line, ledger_a = _ledger()
    print(render(rows, ledger=ledger, tally_line_str=line, ledger_a=ledger_a))
    return 0


if __name__ == "__main__":
    sys.exit(main())
