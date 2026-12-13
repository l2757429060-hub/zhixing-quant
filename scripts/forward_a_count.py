#!/usr/bin/env python3
"""scripts/forward_a_count.py — A 级证据计数看板（只读）。

GOAL §4 的 A 级证据只有一种形态：forward ledger 里 ``backfill=0`` 的**真实前瞻**记录。
「条数」不能只看 ``backfill`` 字段：2026-12-04 那行 backfill 写着 0，``predicted_at`` 却是
12-05 21:53（隔天补跑），粗算会把 A 级证据凭空多算一天。所以本看板与 22:35 验收、连续性
核验同源，判定统一走 ``pipeline.forward_ledger.forward_eligible``（backfill=0 且落盘时间/
归档生成日都不晚于 trade_date）；再把「出票非空」单列一档，因为空预测跑过等于没跑。

输出四块（验收口径逐条对应）：

* ``backfill=0`` 原始标记条数，以及其中真正合格的 A 级条数（两个数字不混在一起）；
* 首条记录 ``trade_date`` 与首条 A 级 ``trade_date``；
* ``predicted_at`` 覆盖率（有值 / 缺失 / 带 +08:00 时区）；
* 断档日列表：从首条记录（已开张则从首条 A 级日）到最近一个已完成交易日的逐交易日扫描，
  每个缺口日给出原因（缺日 / 补录 / 标签异常 / 空预测），周末节假日不算断档。
* 距 6 个月目标：起点 + 183 日历日（口径见 ``reports/forward_backfill_boundary_2026.md``），
  取不早于该日的首个交易日；A 级未开张时给出「下一交易日成功」的投影。

只读：不写台账、不改任何配置。空账返回 0 且 rc=0，不崩。

用法::

    .venv\\Scripts\\python.exe scripts\\forward_a_count.py
    .venv\\Scripts\\python.exe scripts\\forward_a_count.py --json
    .venv\\Scripts\\python.exe scripts\\forward_a_count.py --now 2026-12-08T23:00:00+08:00
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date, datetime, time, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline.forward_ledger import forward_eligible  # noqa: E402 — 有效口径唯一来源
from utils.trading_calendar import (  # noqa: E402
    is_trading_day,
    latest_completed_trading_day,
    shanghai_now,
)

LEDGER = "data/reports/forward_ledger/daily_snapshots.json"
#: forward 快照 22:30 起跑，22:35 之后才算「这一天已经有过落盘机会」。
CHAIN_READY = time(22, 35)
#: 6 个月 = 183 日历日（reports/forward_backfill_boundary_2026.md 的既定口径）。
SIX_MONTH_DAYS = 183


def load_records(path: Path | str) -> list[dict]:
    """读台账记录；文件不存在按空账处理。结构损坏抛 ValueError 由调用方兜。"""
    p = Path(path)
    if not p.exists():
        return []
    with p.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)
    if isinstance(raw, dict):
        records = raw.get("records")
        if records is None:
            return []
        if not isinstance(records, list):
            raise ValueError("台账 records 不是数组")
        return [r for r in records if isinstance(r, dict)]
    if isinstance(raw, list):
        return [r for r in raw if isinstance(r, dict)]
    raise ValueError("台账根节点既不是对象也不是数组")


def _as_date(value) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value)[:10])


def _day_of(record: dict) -> str:
    return str(record.get("trade_date") or "")[:10]


def _safe_eligible(record: dict) -> bool:
    """口径函数抛错按「不是前瞻」处理：宁可低估证据，不能让看板崩。"""
    try:
        return bool(forward_eligible(record))
    except Exception:  # noqa: BLE001
        return False


def _has_predictions(record: dict) -> bool:
    """出票非空：口径与 forward_continuity._usable_predictions 一致。"""
    preds = record.get("predictions")
    if isinstance(preds, list):
        return len(preds) > 0
    if not isinstance(preds, dict):
        return False
    status = record.get("predictions_status")
    if status is not None and str(status) != "ok":
        return False
    return any(preds.get(key) for key in ("consensus", "matched"))


def _usable(record: dict) -> bool:
    return _safe_eligible(record) and _has_predictions(record)


def _predicted_at_info(records: list[dict]) -> dict:
    covered = missing = tz_aware = 0
    for record in records:
        value = str(record.get("predicted_at") or "").strip()
        try:
            ts = datetime.fromisoformat(value)
        except ValueError:
            missing += 1
            continue
        covered += 1
        if ts.tzinfo is not None:
            tz_aware += 1
    total = len(records)
    return {
        "total": total,
        "covered": covered,
        "missing": missing,
        "tz_aware": tz_aware,
        "coverage": (covered / total) if total else 0.0,
    }


def _next_trading_day(day: date) -> date:
    """严格晚于 day 的下一个交易日：今天已过落盘窗口就不该再算今天。"""
    probe = day + timedelta(days=1)
    for _ in range(30):
        if is_trading_day(probe):
            return probe
        probe += timedelta(days=1)
    raise ValueError(f"{day} 之后 30 天内找不到交易日")


def _first_trading_on_or_after(day: date) -> date:
    probe = day
    for _ in range(30):
        if is_trading_day(probe):
            return probe
        probe += timedelta(days=1)
    raise ValueError(f"{day} 起 30 天内找不到交易日")


def summarize(records: list[dict] | None, *, as_of: datetime | None = None,
              ready_at: time = CHAIN_READY, window_start: str | None = None,
              six_month_days: int = SIX_MONTH_DAYS) -> dict:
    """给一批台账记录出计数看板；不读盘不写盘，``as_of`` 只为测试注入。"""
    records = [r for r in (records or []) if isinstance(r, dict)]
    now = as_of or shanghai_now()

    by_day: dict[str, list[dict]] = {}
    for record in records:
        day = _day_of(record)
        if day:
            by_day.setdefault(day, []).append(record)
    inception = min(by_day) if by_day else None

    backfill0 = [r for r in records if r.get("backfill", 0) == 0]
    backfills = [r for r in records if r.get("backfill", 0) != 0]
    eligible = [r for r in backfill0 if _safe_eligible(r)]
    usable = [r for r in eligible if _has_predictions(r)]
    mislabelled = [r for r in backfill0 if not _safe_eligible(r)]
    a_days = sorted({_day_of(r) for r in usable})
    duplicate_days = sorted(({"date": d, "records": len(rows)}
                             for d, rows in by_day.items() if len(rows) > 1),
                            key=lambda item: item["date"])

    first_trade_date = inception
    first_a_trade_date = a_days[0] if a_days else None

    end_day = latest_completed_trading_day(as_of=now, ready_at=ready_at)
    if window_start:
        start_day = _as_date(window_start)
    elif first_a_trade_date:
        start_day = date.fromisoformat(first_a_trade_date)
    elif inception:
        start_day = date.fromisoformat(inception)
    else:
        start_day = None

    def _day_reason(day_iso: str) -> str | None:
        rows = by_day.get(day_iso, [])
        if not rows:
            return "missing"
        if any(_usable(r) for r in rows):
            return None
        if not any(_has_predictions(r) for r in rows):
            return "empty"
        if any(r.get("backfill", 0) != 0 for r in rows):
            return "backfill"
        return "mislabelled"

    gaps: list[dict] = []
    if start_day is not None and start_day <= end_day:
        probe = start_day
        while probe <= end_day:
            if is_trading_day(probe):
                reason = _day_reason(probe.isoformat())
                if reason:
                    gaps.append({"date": probe.isoformat(), "reason": reason})
            probe += timedelta(days=1)

    # 6 个月目标：以首条 A 级日为起点；未开张时按「下一交易日成功落盘」投影。
    start_iso = first_a_trade_date
    projected = False
    if start_iso is None:
        projected = True
        anchor = _next_trading_day(end_day)
        start_iso = anchor.isoformat()
    anchor_date = date.fromisoformat(start_iso)
    nominal = anchor_date + timedelta(days=six_month_days)
    first_trading = _first_trading_on_or_after(nominal)
    days_remaining = max(0, (nominal - _as_date(now)).days)

    state = "EMPTY" if not records else ("OK" if a_days else "NO_START")
    return {
        "state": state,
        "rc": 0,
        "as_of": now.isoformat(),
        "ledger_window": [start_day.isoformat(), end_day.isoformat()] if start_day else None,
        "counts": {
            "records": len(records),
            "backfill0": len(backfill0),
            "a_records": len(eligible),
            "a_records_usable": len(usable),
            "a_days": len(a_days),
            "mislabelled": len(mislabelled),
            "backfill": len(backfills),
            "empty_predictions": len(eligible) - len(usable),
        },
        "first_trade_date": first_trade_date,
        "first_a_trade_date": first_a_trade_date,
        "predicted_at": _predicted_at_info(records),
        "duplicate_days": duplicate_days,
        "gaps": gaps,
        "gap_day_count": len(gaps),
        "target": {
            "established": not projected,
            "projected": projected,
            "start": start_iso,
            "six_month_days": six_month_days,
            "nominal_date": nominal.isoformat(),
            "first_trading_day": first_trading.isoformat(),
            "days_remaining": days_remaining,
        },
    }


def render_text(result: dict, ledger_path: Path | str = LEDGER) -> str:
    counts = result["counts"]
    pred = result["predicted_at"]
    target = result["target"]
    lines = [
        f"A 级证据计数看板（只读）｜as-of {result['as_of']}",
        f"账本：{ledger_path}",
        "",
        "| 指标 | 值 |",
        "|---|---|",
        f"| 台账记录总数 | {counts['records']} |",
        f"| backfill=0（原始标记） | {counts['backfill0']} |",
        f"| A 级记录（forward_eligible） | {counts['a_records']} |",
        f"| 其中出票非空（可统计） | {counts['a_records_usable']} |",
        f"| 有效交易日（去重） | {counts['a_days']} |",
        f"| 标签异常（backfill=0 但非前瞻） | {counts['mislabelled']} |",
        f"| 补录（backfill>0） | {counts['backfill']} |",
        f"| 空预测（合格但没出票） | {counts['empty_predictions']} |",
        f"| 首条记录 trade_date | {result['first_trade_date'] or '无'} |",
        f"| 首条 A 级 trade_date | {result['first_a_trade_date'] or '无'} |",
        (f"| predicted_at 覆盖 | {pred['covered']}/{pred['total']}"
         f"（{pred['coverage'] * 100:.1f}%，带时区 {pred['tz_aware']}） |"),
        f"| 重复 snapshot 日 | {len(result['duplicate_days'])} |",
        f"| 断档交易日 | {result['gap_day_count']} |",
        "",
    ]
    if result["duplicate_days"]:
        lines.append("重复 snapshot 日："
                     + "、".join(f"{d['date']}({d['records']} 条)" for d in result["duplicate_days"]))
        lines.append("")
    if result["ledger_window"]:
        lines.append(f"扫描窗口：{result['ledger_window'][0]} ~ {result['ledger_window'][1]}")
        if result["gaps"]:
            lines.append("断档日：")
            for gap in result["gaps"]:
                lines.append(f"- {gap['date']}｜{gap['reason']}")
        else:
            lines.append("断档日：无")
        lines.append("")
    else:
        lines.append("断档日：无（台账为空，无可扫描窗口）")
        lines.append("")

    if target["established"]:
        lines.append(f"6 个月目标：起点 {target['start']} + {target['six_month_days']} 日 = "
                     f"{target['nominal_date']}（首个交易日 {target['first_trading_day']}），"
                     f"距名义日还有 {target['days_remaining']} 日历日")
    else:
        lines.append(f"6 个月目标：A 级未开张；若 {target['start']} 首条成功，名义日 "
                     f"{target['nominal_date']}（首个交易日 {target['first_trading_day']}），"
                     f"距名义日还有 {target['days_remaining']} 日历日（投影，不是已有证据）")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="A 级证据计数看板（只读）")
    parser.add_argument("--ledger", default=LEDGER, help=f"台账路径（默认 {LEDGER}）")
    parser.add_argument("--now", default=None, help="评估时点 ISO 时间戳（测试注入）")
    parser.add_argument("--window-start", default=None, help="断档扫描起点（默认首条 A 级/首条记录）")
    parser.add_argument("--json", action="store_true", help="输出机器可读 JSON")
    args = parser.parse_args(argv)

    path = Path(args.ledger) if Path(args.ledger).is_absolute() else ROOT / args.ledger
    as_of = datetime.fromisoformat(args.now) if args.now else None
    try:
        records = load_records(path)
    except (json.JSONDecodeError, ValueError, OSError) as exc:
        print(f"台账不可读：{path}｜{exc}", file=sys.stderr)
        return 2

    result = summarize(records, as_of=as_of, window_start=args.window_start)
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=1))
    else:
        print(render_text(result, path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
