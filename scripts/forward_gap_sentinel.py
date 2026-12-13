#!/usr/bin/env python3
"""scripts/forward_gap_sentinel.py — forward 断更 + A 级计数哨兵（q-646）

一条命令回答四个问题，全部只读 ``data/reports/forward_ledger/daily_snapshots.json``：

1. 今天（或最近一个「该落盘的」交易日）有没有 ``backfill=0`` 的**真实**记录？
2. 真实记录一共几天、连着覆盖了几个交易日、首条是哪天？
3. 断更了几个交易日（最近一条真实记录 → 参考交易日）？
4. 离「满 6 个月」还差多少（名义日 / 首个可达成交易日 / 剩余日历日与交易日）？

**「真实」只有一个口径**：``pipeline.forward_ledger.forward_eligible``。
``backfill=0`` 不够——2026-12-04 那行 backfill 写 0，``predicted_at`` 却是 12-05 21:53，
按标记粗算会凭空多一天 A 级证据（``forward_continuity`` 称这类为 mislabelled）。
所以本脚本把 ``backfill=0 但不 eligible`` 单独列成「标签异常」，并给出原因。

和邻居的分工（不重复实现，只做汇总）：

* ``forward_continuity.py`` 逐日分五类 + 断更 ≥2 写告警（有状态、会写盘）；
* ``forward_extrapolate.py`` 算 6 个月外推收益（要行情，重）；
* 本脚本**不写盘、不拉行情、不改台账/日历**，只给一行结论 + 退出码，适合 cron/门禁。

三态退出码（与 ``forward_snapshot_check.py`` 同语义）::

    0  OK          参考交易日有真实记录且无断更
    1  GAP         有真实记录，但最近真实日之后有交易日空档（或缺当日）
    2  CANNOT_RUN  台账不存在/读不懂/日期非法/一条真实记录都没有

用法（收工前/开盘前一条命令）::

    .venv\\Scripts\\python.exe scripts/forward_gap_sentinel.py
    .venv\\Scripts\\python.exe scripts/forward_gap_sentinel.py --json
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.forward_ledger import forward_eligible, ledger_path  # noqa: E402 — 真实口径唯一来源
from utils.trading_calendar import (  # noqa: E402
    CalendarCoverageError,
    is_trading_day,
    latest_completed_trading_day,
    shanghai_now,
    trading_days_between,
)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

#: AUTONOMY §2 主指标：「forward ledger 的 6 个月实盘外推收益」。半年按日历日 183 天
#: （与 ``scripts/autonomy_gate_check.SIX_MONTH_DAYS`` 同值，单测守着不漂移）。
SIX_MONTH_DAYS = 183
#: forward 快照 22:30 起跑；22:35 之后当天才算「已经有过落盘机会」（同 forward_continuity）。
CHAIN_READY = time(22, 35)


def _trade_date(record: dict[str, Any]) -> date | None:
    raw = str(record.get("trade_date") or "")[:10]
    try:
        return date.fromisoformat(raw) if raw else None
    except ValueError:
        return None


def reject_reason(record: dict[str, Any]) -> str:
    """一条 ``backfill=0`` 记录为什么不算真实前瞻（人话原因；空串 = 算）。"""
    if record.get("backfill", 0) != 0:
        return f"backfill={record.get('backfill')!r}（补录，不算前瞻）"
    trade = _trade_date(record)
    if trade is None:
        return f"trade_date 非法：{record.get('trade_date')!r}"
    predicted = str(record.get("predicted_at") or "")
    if not predicted:
        return "predicted_at 缺失（无法证明是当日落盘）"
    try:
        predicted_day = date.fromisoformat(predicted[:10])
    except ValueError:
        return f"predicted_at 非法：{predicted!r}"
    if predicted_day > trade:
        return f"predicted_at {predicted} 晚于 trade_date（隔日补跑，标签异常）"
    cutoff = record.get("data_cutoff")
    generated = str((cutoff.get("archive_generated_at") if isinstance(cutoff, dict) else "") or "")
    if generated:
        try:
            if date.fromisoformat(generated[:10]) > trade:
                return f"引用归档生成日 {generated} 晚于 trade_date（用了隔日归档）"
        except ValueError:
            return f"archive_generated_at 非法：{generated!r}"
    if not forward_eligible(record):
        return "forward_eligible=false（口径函数否决）"
    return ""


def _next_trading_day(day: date) -> tuple[date | None, str]:
    """≥ ``day`` 的第一个交易日；日历没覆盖到那一年的返回 (None, 说明)。"""
    probe = day
    for _ in range(30):
        try:
            if is_trading_day(probe):
                return probe, ""
        except CalendarCoverageError as exc:
            return None, f"交易日历未覆盖 {probe.year} 年（{exc}）"
        probe += timedelta(days=1)
    return None, f"{day} 起 30 个日历日内找不到交易日"


def analyze(records: list[Any], *, now: datetime | None = None,
            six_month_days: int = SIX_MONTH_DAYS) -> dict[str, Any]:
    """纯函数：记录列表 → 结论字典（不读盘、不写盘）。"""
    now = now or shanghai_now()
    if now.tzinfo is None:
        now = now.replace(tzinfo=shanghai_now().tzinfo)
    today = now.date()
    reference = latest_completed_trading_day(now, ready_at=CHAIN_READY)

    rows = [r for r in (records or []) if isinstance(r, dict)]
    bad_dates = sorted({str(r.get("trade_date")) for r in rows if _trade_date(r) is None})
    if bad_dates:
        return {"verdict": "CANNOT_RUN", "rc": 2, "today": today.isoformat(),
                "reference_day": reference.isoformat(), "rows": len(rows),
                "reason": f"台账里有 {len(bad_dates)} 个非法 trade_date：{bad_dates[:5]}"}

    real: dict[date, list[dict[str, Any]]] = {}
    backfill0: dict[date, int] = {}
    excluded: list[dict[str, Any]] = []
    for row in rows:
        day = _trade_date(row)
        if day is None:
            continue
        if row.get("backfill", 0) == 0:
            backfill0[day] = backfill0.get(day, 0) + 1
        if forward_eligible(row):
            real.setdefault(day, []).append(row)
        else:
            excluded.append({"trade_date": day.isoformat(),
                             "backfill": row.get("backfill"), "reason": reject_reason(row)})

    result: dict[str, Any] = {
        "today": today.isoformat(),
        "reference_day": reference.isoformat(),
        "today_is_trading_day": _safe_trading(today),
        "today_due": bool(today >= reference and now.time() >= CHAIN_READY),
        "rows": len(rows),
        "backfill0_rows": sum(backfill0.values()),
        "backfill0_real_rows": sum(len(v) for v in real.values()),
        "excluded": excluded,
    }
    if not real:
        result.update({"verdict": "CANNOT_RUN", "rc": 2,
                       "reason": f"台账 {len(rows)} 条里没有一条真实前瞻（backfill=0 且 forward_eligible）"})
        return result

    first_day, last_day = min(real), max(real)
    first_row = min(real[first_day], key=lambda r: str(r.get("predicted_at") or ""))
    streak = 1
    probe = last_day - timedelta(days=1)
    while probe >= first_day and _safe_trading(probe) and probe in real:
        streak += 1
        probe -= timedelta(days=1)
    gap = 0
    if reference > last_day:
        try:
            gap = trading_days_between(last_day, reference)
        except CalendarCoverageError as exc:
            result.update({"verdict": "CANNOT_RUN", "rc": 2,
                           "reason": f"断更区间跨出日历覆盖：{exc}"})
            return result

    target = first_day + timedelta(days=six_month_days)
    first_possible, calendar_note = _next_trading_day(target)
    remaining_calendar = ((first_possible or target) - today).days
    try:
        remaining_trading = max(0, trading_days_between(today, first_possible or target))
    except CalendarCoverageError:
        remaining_trading = None

    result.update({
        "first_real": first_day.isoformat(),
        "first_real_at": first_row.get("predicted_at") or first_row.get("captured_at"),
        "last_real": last_day.isoformat(),
        "last_real_at": max(str(r.get("predicted_at") or "") for r in real[last_day]) or None,
        "real_days": len(real),
        "streak_days": streak,
        "streak_start": (last_day - timedelta(days=streak - 1)).isoformat(),
        "gap_trading_days": gap,
        "today_has_real": today in real,
        "six_month": {
            "start": first_day.isoformat(),
            "span_days": (last_day - first_day).days,
            "target_calendar": target.isoformat(),
            "first_possible_day": first_possible.isoformat() if first_possible else None,
            "note": calendar_note,
            "remaining_calendar_days": remaining_calendar,
            "remaining_trading_days": remaining_trading,
            "satisfied": (last_day - first_day).days >= six_month_days,
        },
        "per_day": {d.isoformat(): len(v) for d, v in sorted(real.items())},
    })
    ok = gap == 0
    result.update({"verdict": "OK" if ok else "GAP", "rc": 0 if ok else 1})
    return result


def _safe_trading(day: date) -> bool | None:
    try:
        return is_trading_day(day)
    except CalendarCoverageError:
        return None


def render(result: dict[str, Any]) -> str:
    lines = [f"参考日={result['reference_day']}  今日={result['today']}"
             + ("（交易日，22:35 前不判）" if result.get("today_is_trading_day") else "（非交易日）")]
    if result["verdict"] == "CANNOT_RUN":
        lines.append(f"CANNOT_RUN｜{result.get('reason')}")
        if result.get("excluded"):
            lines.append(f"不计真实的记录 {len(result['excluded'])} 条：")
            lines += [f"  {e['trade_date']} backfill={e['backfill']!r}：{e['reason']}"
                      for e in result["excluded"]]
        return "\n".join(lines)

    six = result["six_month"]
    lines.append(f"真实记录（backfill=0 且 forward_eligible）：{result['backfill0_real_rows']} 条 / "
                 f"{result['real_days']} 个交易日（台账 {result['rows']} 条，backfill=0 共 "
                 f"{result['backfill0_rows']} 条）")
    lines.append(f"  首条 {result['first_real']} predicted_at={result['first_real_at']}")
    lines.append(f"  最近 {result['last_real']}｜连续覆盖 {result['streak_days']} 个交易日"
                 f"（起点 {result['streak_start']}）")
    lines.append(f"  当日是否有真实记录：{'有' if result['today_has_real'] else '无'}")
    lines.append(f"断更：{result['gap_trading_days']} 个交易日（{result['last_real']} → 参考日）")
    span = f"起点 {six['start']} → 名义 {six['target_calendar']}"
    if six["first_possible_day"]:
        span += f"（首个可达成交易日 {six['first_possible_day']}）"
    if six["satisfied"]:
        lines.append(f"6 个月：跨度 {six['span_days']} 天 ≥ {SIX_MONTH_DAYS}，已满")
    else:
        tail = f"尚差 {six['remaining_calendar_days']} 个日历日"
        if six["remaining_trading_days"] is not None:
            tail += f" / {six['remaining_trading_days']} 个交易日"
        lines.append(f"6 个月：{span}，{tail}")
    if six["note"]:
        lines.append(f"  注意：{six['note']}")
    if result["excluded"]:
        lines.append(f"不计真实 {len(result['excluded'])} 条：")
        lines += [f"  {e['trade_date']} backfill={e['backfill']!r}：{e['reason']}"
                  for e in result["excluded"]]
    lines.append(f"\n{result['verdict']}｜参考日 {result['reference_day']} 真实记录 "
                 f"{result['per_day'].get(result['reference_day'], 0)} 条")
    return "\n".join(lines)


def load_records(ledger: Path) -> list[dict[str, Any]]:
    payload = json.loads(ledger.read_text(encoding="utf-8"))
    rows = payload.get("records") if isinstance(payload, dict) else None
    if not isinstance(rows, list):
        raise ValueError("台账里没有 records 数组")
    return [row for row in rows if isinstance(row, dict)]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="forward 断更 + A 级计数哨兵（只读）")
    parser.add_argument("--ledger", default=None, help="台账路径；缺省走 pipeline.forward_ledger.ledger_path()")
    parser.add_argument("--now", default=None, help="注入当前时间（测试/复盘用，ISO8601）")
    parser.add_argument("--json", action="store_true", help="机器可读输出")
    args = parser.parse_args(argv)

    ledger = Path(args.ledger) if args.ledger else Path(ledger_path())
    now = None
    if args.now:
        try:
            now = datetime.fromisoformat(args.now)
        except ValueError:
            print(f"CANNOT_RUN --now 非法：{args.now!r}")
            return 2
    if not ledger.is_file():
        print(f"CANNOT_RUN 台账不存在：{ledger}")
        return 2
    try:
        rows = load_records(ledger)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"CANNOT_RUN 台账读不懂：{type(exc).__name__}: {exc}")
        return 2

    try:
        result = analyze(rows, now=now)
    except CalendarCoverageError as exc:
        print(f"CANNOT_RUN 交易日历不覆盖：{exc}")
        return 2
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(render(result))
    return result["rc"]


if __name__ == "__main__":
    raise SystemExit(main())
