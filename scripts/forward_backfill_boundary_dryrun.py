#!/usr/bin/env python3
"""scripts/forward_backfill_boundary_dryrun.py — 补跑边界预演（q-664 / b-544）

在**内存里**合成四种「12-07 首晚」情形，分别调用两个既有只读判据：

* ``scripts/forward_gap_sentinel.py::analyze`` —— A 级起点、名义满 6 月、首个可达成交易日
* ``scripts/forward_continuity.py::scan`` —— 逐交易日缺日/空预测/补录/标签异常

输出「A 级起点差异 + 满 6 个月节点平移表」。**不读、不写生产台账**：两个被调函数都是
纯函数，``now`` / ``start`` / ``end`` 全部显式注入，合成记录只活在本次进程里。

四种情形（也是唯一允许的四种，见 q-664 accept）::

    on_time               12-07 当晚成功（基线）
    next_day_backfill     12-07 失败 → 12-08 补录 12-07 + 12-08 当晚成功
    both_failed           12-07/12-08 两晚都失败 → 12-09 只有两条补录行
    on_time_plus_backfill 12-07 当晚成功，另有一条 12-04 补录行

口径提醒：``backfill=1`` 的补录行永远不计入 A 级证据
（``pipeline.forward_ledger.forward_eligible``）。所以「12-08 补跑」不会把起点拉回
12-07，只能让 12-08 成为起点；补录行唯一的作用是让连续性多一个「补录」日。

用法::

    python scripts/forward_backfill_boundary_dryrun.py
    python scripts/forward_backfill_boundary_dryrun.py --json
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for candidate in (ROOT, ROOT / "scripts"):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

import forward_continuity as continuity  # noqa: E402 — 同目录只读判据
import forward_gap_sentinel as sentinel  # noqa: E402 — 同目录只读判据
from utils.trading_calendar import (  # noqa: E402
    CalendarCoverageError,
    is_trading_day,
    trading_days_between,
    year_provenance,
)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

#: 6 个月按日历日 183 天；从哨兵取常量，避免两处各写一个数。
SIX_MONTH_DAYS = sentinel.SIX_MONTH_DAYS
#: 预演固定在上海时间；分析时点均为「当晚 23:00」或「补录日 20:00」。
MIN_GAP = 2
#: 一条合成预测的票数；只用于让 ``forward_continuity._usable_predictions`` 认「出了票」。
CODES = ("600000", "000001", "300750")

SCENARIOS: tuple[dict[str, Any], ...] = (
    {
        "key": "on_time",
        "title": "当晚成功（基线）",
        "as_of": "2026-12-07T23:00:00+08:00",
        "window_start": "2026-12-07",
        "records": [
            {"trade_date": "2026-12-07", "backfill": 0,
             "predicted_at": "2026-12-07T22:35:05+08:00"},
        ],
        "note": "12-07 22:30 链正常落盘，A 级起点=12-07。",
    },
    {
        "key": "next_day_backfill",
        "title": "次日补跑",
        "as_of": "2026-12-08T23:00:00+08:00",
        "window_start": "2026-12-07",
        "records": [
            {"trade_date": "2026-12-07", "backfill": 1,
             "predicted_at": "2026-12-08T21:00:00+08:00"},
            {"trade_date": "2026-12-08", "backfill": 0,
             "predicted_at": "2026-12-08T22:35:05+08:00"},
        ],
        "note": "12-07 补录行 backfill=1，不计 A 级；12-08 当晚成功才建立起点。",
    },
    {
        "key": "both_failed",
        "title": "两晚都失败",
        "as_of": "2026-12-09T20:00:00+08:00",
        "window_start": "2026-12-07",
        "records": [
            {"trade_date": "2026-12-07", "backfill": 1,
             "predicted_at": "2026-12-09T19:00:00+08:00"},
            {"trade_date": "2026-12-08", "backfill": 1,
             "predicted_at": "2026-12-09T19:05:00+08:00"},
        ],
        "note": "两晚都没有真实前瞻；12-09 的补录行仍是 backfill=1，起点未建立。",
    },
    {
        "key": "on_time_plus_backfill",
        "title": "当晚成功另有补录行",
        "as_of": "2026-12-07T23:00:00+08:00",
        "window_start": "2026-12-04",
        "records": [
            {"trade_date": "2026-12-04", "backfill": 1,
             "predicted_at": "2026-12-07T20:00:00+08:00"},
            {"trade_date": "2026-12-07", "backfill": 0,
             "predicted_at": "2026-12-07T22:35:05+08:00"},
        ],
        "note": "旧补录行与 12-07 真实行并存；起点/节点应完全不变。",
    },
)


def _record(spec: dict[str, Any]) -> dict[str, Any]:
    """把场景描述补成一条结构完整的合成台账记录（不写盘）。"""
    day = str(spec["trade_date"])
    return {
        "record_type": "daily_forecast_snapshot",
        "trade_date": day,
        "predicted_at": str(spec["predicted_at"]),
        "backfill": int(spec["backfill"]),
        "predictions_status": "ok",
        "predictions": {
            "consensus": [{"rank": i + 1, "code": code} for i, code in enumerate(CODES)],
            "matched": [],
        },
        "data_cutoff": {"archive_generated_at": f"{day}T15:10:00+08:00"},
    }


def _shift_trading_days(start: str | None, end: str | None) -> int | None:
    """(start, end] 的交易日数；任一端缺失或日历不覆盖时返回 None。"""
    if not start or not end:
        return None
    try:
        return trading_days_between(start, end)
    except CalendarCoverageError:
        return None


def _next_trading_day_after(day: date) -> date | None:
    """严格晚于 ``day`` 的第一个交易日；日历不覆盖时返回 None。"""
    probe = day + timedelta(days=1)
    for _ in range(30):
        try:
            if is_trading_day(probe):
                return probe
        except CalendarCoverageError:
            return None
        probe += timedelta(days=1)
    return None


def _node(start: date) -> dict[str, Any]:
    """给定 A 级起点，算名义满 6 月日与首个可达成交易日（复用哨兵同一函数）。"""
    target = start + timedelta(days=SIX_MONTH_DAYS)
    first_possible, calendar_note = sentinel._next_trading_day(target)
    return {
        "start": start.isoformat(),
        "target_calendar": target.isoformat(),
        "first_possible_day": first_possible.isoformat() if first_possible else None,
        "first_possible_provenance": (year_provenance(first_possible)
                                      if first_possible else None),
        "calendar_note": calendar_note,
    }


def _projection(reference_day: str) -> dict[str, Any] | None:
    """起点未建立时的最早可能：参考日之后的第一个交易日若成功。"""
    try:
        ref = date.fromisoformat(reference_day)
    except ValueError:
        return None
    candidate = _next_trading_day_after(ref)
    if candidate is None:
        return None
    node = _node(candidate)
    node["assumption"] = f"{candidate.isoformat()} 当晚快照成功"
    return node


def evaluate(scenario: dict[str, Any]) -> dict[str, Any]:
    """跑一个情形：先哨兵、再连续性；返回结构化结果（不写盘、不改输入）。"""
    records = [_record(spec) for spec in scenario["records"]]
    now = datetime.fromisoformat(str(scenario["as_of"]))
    sentinel_result = sentinel.analyze(records, now=now, six_month_days=SIX_MONTH_DAYS)
    reference_day = str(sentinel_result.get("reference_day") or now.date().isoformat())
    continuity_result = continuity.scan(
        records,
        start=str(scenario["window_start"]),
        end=reference_day,
        min_gap=MIN_GAP,
    )

    start = sentinel_result.get("first_real")
    six = sentinel_result.get("six_month") or {}
    node = {
        "start": start,
        "target_calendar": six.get("target_calendar"),
        "first_possible_day": six.get("first_possible_day"),
        "first_possible_provenance": (year_provenance(six["first_possible_day"])
                                      if six.get("first_possible_day") else None),
        "calendar_note": six.get("note") or "",
    }
    projection = _projection(reference_day) if start is None else None

    return {
        "key": scenario["key"],
        "title": scenario["title"],
        "as_of": str(scenario["as_of"]),
        "window": [str(scenario["window_start"]), reference_day],
        "note": scenario["note"],
        "a_start": start,
        "a_start_projected": start is None and projection is not None,
        "a_start_effective": start or (projection or {}).get("start"),
        "node": node,
        "projection": projection,
        "sentinel": {
            "verdict": sentinel_result.get("verdict"),
            "rc": sentinel_result.get("rc"),
            "reference_day": reference_day,
            "real_days": sentinel_result.get("real_days"),
            "backfill0_real_rows": sentinel_result.get("backfill0_real_rows"),
            "gap_trading_days": sentinel_result.get("gap_trading_days"),
            "excluded": sentinel_result.get("excluded") or [],
            "reason": sentinel_result.get("reason") or "",
        },
        "continuity": {
            "state": continuity_result.get("state"),
            "rc": continuity_result.get("rc"),
            "counts": continuity_result.get("counts") or {},
            "longest_run": continuity_result.get("longest_run"),
            "gaps": continuity_result.get("gaps") or [],
            "reason": continuity_result.get("reason") or "",
        },
    }


def run() -> dict[str, Any]:
    """四种情形全部干跑，并相对基线算平移。"""
    baseline = evaluate(SCENARIOS[0])
    base_start = baseline["a_start_effective"]
    base_target = baseline["node"]["target_calendar"]
    base_node = (baseline["node"]["first_possible_day"]
                 or (baseline["projection"] or {}).get("first_possible_day"))

    results = []
    for scenario in SCENARIOS:
        row = evaluate(scenario)
        effective = row["a_start_effective"]
        target = (row["node"]["target_calendar"]
                  or (row["projection"] or {}).get("target_calendar"))
        node_day = (row["node"]["first_possible_day"]
                    or (row["projection"] or {}).get("first_possible_day"))
        row["shift"] = {
            "start_trading_days": _shift_trading_days(base_start, effective),
            "start_calendar_days": (
                (date.fromisoformat(effective) - date.fromisoformat(base_start)).days
                if effective and base_start else None
            ),
            "target_calendar_days": (
                (date.fromisoformat(target) - date.fromisoformat(base_target)).days
                if target and base_target else None
            ),
            "node_trading_days": _shift_trading_days(base_node, node_day),
            "node_calendar_days": (
                (date.fromisoformat(node_day) - date.fromisoformat(base_node)).days
                if node_day and base_node else None
            ),
            "projected": bool(row["a_start_projected"]),
        }
        results.append(row)

    return {
        "baseline": baseline["key"],
        "six_month_days": SIX_MONTH_DAYS,
        "scenarios": results,
        "headline": _headline(results),
    }


def _headline(results: list[dict[str, Any]]) -> list[str]:
    """从结果里算出的四条结论（不手工填日期，避免报告与脚本漂移）。"""
    by_key = {row["key"]: row for row in results}
    base = by_key["on_time"]
    backfill = by_key["next_day_backfill"]
    failed = by_key["both_failed"]
    extra = by_key["on_time_plus_backfill"]

    def _fmt(value: int | None, unit: str) -> str:
        return "未定" if value is None else f"{value:+d} {unit}"

    base_node = base["node"]["first_possible_day"]
    backfill_node = backfill["node"]["first_possible_day"]
    backfill_target = backfill["node"]["target_calendar"]
    provenance = backfill["node"]["first_possible_provenance"] or "unknown"
    node_note = (
        f"（名义日 {backfill_target} 非交易日，按 {provenance} 日历顺延到 {backfill_node}）"
        if backfill_target != backfill_node else ""
    )
    lines = [
        f"补录不计 A 级：次日补跑场景的 12-07 行 reason="
        f"{backfill['sentinel']['excluded'][0]['reason'] if backfill['sentinel']['excluded'] else '-'}；"
        f"起点从 {base['a_start']} 移到 {backfill['a_start']}。",
        f"次日补跑的代价：起点 {_fmt(backfill['shift']['start_trading_days'], '交易日')}，"
        f"名义满 6 月 {_fmt(backfill['shift']['target_calendar_days'], '日历日')}，"
        f"但首个可达成交易日 {backfill_node} 相对基线 {base_node} 平移 "
        f"{_fmt(backfill['shift']['node_trading_days'], '交易日')}{node_note}。",
        f"两晚都失败：真实记录 0 条，哨兵 {failed['sentinel']['verdict']}；"
        f"连续性 {failed['continuity']['state']}；若 {failed['projection']['assumption'] if failed['projection'] else '下一交易日'}，"
        f"起点 {failed['a_start_effective']}，首个可达成 "
        f"{failed['projection']['first_possible_day'] if failed['projection'] else '-'}，"
        f"相对基线 {_fmt(failed['shift']['node_trading_days'], '交易日')}。",
        f"另有补录行（{extra['title']}）：起点 {extra['a_start']}、"
        f"首个可达成 {extra['node']['first_possible_day']} 与基线一致，"
        f"补录行只进 continuity 的 backfill 计数，不进 A 级。",
    ]
    return lines


def render_markdown(result: dict[str, Any]) -> str:
    """报告/终端共用的平移表（Markdown）。"""
    lines = [
        "| 情形 | as-of（参考日） | 窗口 | A 级起点 | 名义满 6 月 | 首个可达成 | 起点平移 | 节点平移 | 哨兵 | 连续性 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in result["scenarios"]:
        start = row["a_start"] or f"未建立（投影 {row['a_start_effective']}）"
        target = (row["node"]["target_calendar"]
                  or (row["projection"] or {}).get("target_calendar") or "-")
        node = (row["node"]["first_possible_day"]
                or (row["projection"] or {}).get("first_possible_day") or "-")
        shift = row["shift"]
        start_shift = ("未定" if shift["start_trading_days"] is None
                       else f"{shift['start_trading_days']:+d} 交易日")
        node_shift = ("未定" if shift["node_trading_days"] is None
                      else f"{shift['node_trading_days']:+d} 交易日")
        if shift["projected"]:
            start_shift += "（投影）"
            node_shift += "（投影）"
        counts = row["continuity"]["counts"]
        continuity_text = (f"{row['continuity']['state']}"
                           f"（补录 {counts.get('backfill', 0)}｜"
                           f"缺日 {counts.get('missing', 0)}）")
        lines.append(
            f"| {row['title']} | {row['as_of'][:16].replace('T', ' ')}"
            f"（{row['sentinel']['reference_day']}） | {row['window'][0]}~{row['window'][1]}"
            f" | {start} | {target} | {node} | {start_shift} | {node_shift}"
            f" | {row['sentinel']['verdict']} | {continuity_text} |"
        )
    return "\n".join(lines)


def render(result: dict[str, Any]) -> str:
    lines = [
        f"补跑边界预演（合成台账，不写盘）｜6 个月 = {result['six_month_days']} 日历日",
        render_markdown(result),
        "",
        "结论：",
    ]
    lines += [f"- {line}" for line in result["headline"]]
    lines.append("")
    lines.append("逐情形细节：")
    for row in result["scenarios"]:
        counts = row["continuity"]["counts"]
        lines.append(
            f"- {row['title']}｜{row['note']}"
            f"｜哨兵 {row['sentinel']['verdict']} rc={row['sentinel']['rc']}"
            f" 真实 {row['sentinel']['backfill0_real_rows'] or 0} 条"
            f"｜连续性 {row['continuity']['state']} 有效={counts.get('valid', 0)}"
            f" 补录={counts.get('backfill', 0)} 缺日={counts.get('missing', 0)}"
            f" 空预测={counts.get('empty', 0)} 标签异常={counts.get('mislabelled', 0)}"
        )
        if row["sentinel"]["excluded"]:
            for item in row["sentinel"]["excluded"]:
                lines.append(f"    · 不计真实：{item['trade_date']} {item['reason']}")
        for gap in row["continuity"]["gaps"]:
            lines.append(f"    · 断更告警：{gap['signature']}（{gap['trading_days']} 交易日）"
                         f" {gap['detail']}")
        if row["node"]["calendar_note"]:
            lines.append(f"    · 日历：{row['node']['calendar_note']}")
        if row["projection"]:
            lines.append(f"    · 投影假设：{row['projection']['assumption']}；"
                         f"起点 {row['projection']['start']}，首个可达成 "
                         f"{row['projection']['first_possible_day']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="补跑边界预演（合成台账，只读不写）")
    parser.add_argument("--json", action="store_true", help="输出结构化结果")
    args = parser.parse_args(argv)
    result = run()
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(render(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
