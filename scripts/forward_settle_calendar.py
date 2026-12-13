#!/usr/bin/env python3
"""scripts/forward_settle_calendar.py — 首条 forward 快照的 5/20 日结算日历（q-335）

口径与 ``pipeline/forward_score.py`` 一致（不是另一套）：

* 信号日 ``trade_date`` 收盘后出名单；
* **入场日** = 信号日的下一个交易日（``entry_rule=next_trading_day``）；
* 持有 ``horizon`` 个交易日：**入场日记为第 1 根 bar**，结算日 = 入场日之后第
  ``horizon-1`` 个交易日（``forward_score.exit_pos = i + horizon - 1``）；
* **停牌不是日历事件**：个股当日无 bar 时日历结算日不变，兑现走 ``forward_score``
  的 ``skipped`` / 最新可用收盘 mark，不把整张日历往后推。

覆盖边界（不许静默回退）：

* ``utils.trading_calendar`` 只核实到 2026 年（``config/trading_calendar.json``）。
  首条快照 12-07 + 20 日 = 2027-01-04，已经越界。
* 越界日期不编造休市安排：按「工作日 + 已知临时休市（2027-01-01，取自
  ``scripts/paper_calendar.py`` 的 ``HOLIDAYS``）」回退，并把该档标
  ``level=provisional``；输出里写 ``coverage_gap``。2027 的交易所休市安排核实前，
  这些日期不得当成已核实的交易日签字。

交叉验证：``cross_check()`` 用 ``scripts/paper_calendar.py`` 的
``nth_trading_day`` 逐日对账，差异必须为 0；只对 paper 规则完备的窗口
（2026-10-08 之后，2026 法定长假已过、2027 只有元旦）负责，窗口外不硬凑。

用法::

    .venv\\Scripts\\python.exe scripts\\forward_settle_calendar.py --date 2026-12-07
    .venv\\Scripts\\python.exe scripts\\forward_settle_calendar.py --date 2026-12-07 --json
    .venv\\Scripts\\python.exe scripts\\forward_settle_calendar.py --check-cross

退出码：0 生成成功且交叉验证 0 差异｜1 交叉验证有差异｜2 参数/覆盖无法判定。
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.trading_calendar import (  # noqa: E402 — 交易日历唯一来源
    CalendarCoverageError,
    calendar_info,
    is_trading_day,
    latest_completed_trading_day,
    year_provenance,
)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

HORIZONS = (5, 20)
ENTRY_RULE = "next_trading_day"
EXIT_RULE = "entry day = bar 1; settle on the (horizon-1)-th trading day after entry"
#: 越界年份的临时休市（只认已有人写下的，不自己发明）：paper_calendar.py 的 HOLIDAYS。
#: 2027 起 config 已有 ``provisional`` 区间（q-405），这里的兜底只对**完全没登记**的年份负责。
PROVISIONAL_CLOSED = {date(2027, 1, 1)}
PROVISIONAL_SOURCE = ("config/trading_calendar.json provisional.2027（农历锚点+放假办法推算，"
                      "官方 2027 休市表未发布；推算脚本 scripts/trading_calendar_provisional.py）")
DEFAULT_OUT = ROOT / "data" / "reports" / "forward_ledger" / "settle_calendar.json"
#: 交叉验证窗口：paper_calendar 的规则从这里起才与交易所日历等价
CROSS_FROM = date(2026, 10, 8)
CROSS_UNTIL = date(2026, 12, 31)   # paper 只认元旦，2027 春节之后两边必然分叉，对账窗口收在已核实年末
CROSS_DAYS = 240


def _load_paper_calendar():
    spec = importlib.util.spec_from_file_location(
        "paper_calendar_for_crosscheck", ROOT / "scripts" / "paper_calendar.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _is_open(day: date) -> tuple[bool, str]:
    """(是否开盘, 口径等级)。已核实年份 verified；有表未核实（provisional）沿用表但降级；
    完全没登记的年份只回退工作日 + 临时休市。"""
    try:
        return bool(is_trading_day(day)), (year_provenance(day.year) or "provisional")
    except CalendarCoverageError:
        return (day.weekday() < 5 and day not in PROVISIONAL_CLOSED), "provisional"


def next_trading_day(day: date) -> tuple[date, str]:
    """严格晚于 ``day`` 的下一个交易日。"""
    level = "verified"
    while True:
        day += timedelta(days=1)
        opened, ll = _is_open(day)
        level = "provisional" if ll == "provisional" else level
        if opened:
            return day, level


def nth_after(start: date, n: int) -> tuple[date, str]:
    """``start`` 之后第 ``n`` 个交易日（不含 start）；n<=0 返回 start 本身。"""
    if n <= 0:
        return start, "verified"
    day, got, level = start, 0, "verified"
    while got < n:
        step, ll = next_trading_day(day)
        day = step
        level = "provisional" if ll == "provisional" else level
        got += 1
    return day, level


def settlement(trade_date: date, horizon: int) -> dict:
    if horizon <= 0:
        raise ValueError(f"horizon 必须为正整数: {horizon!r}")
    entry, entry_level = next_trading_day(trade_date)
    if horizon == 1:
        return {"horizon": 1, "entry_date": entry.isoformat(),
                "settle_date": entry.isoformat(), "level": entry_level}
    exit_date, exit_level = nth_after(entry, horizon - 1)
    level = "provisional" if "provisional" in (entry_level, exit_level) else "verified"
    return {"horizon": horizon, "entry_date": entry.isoformat(),
            "settle_date": exit_date.isoformat(), "level": level}


def calendar(trade_date: date, horizons: tuple[int, ...] = HORIZONS) -> dict:
    rows = [settlement(trade_date, h) for h in horizons]
    info = calendar_info()
    verified_years = [y for y in info["covered_years"] if y not in info["provisional_years"]]
    coverage = {"verified_years": verified_years,
                "provisional_years": info["provisional_years"],
                "provisional_source": PROVISIONAL_SOURCE,
                "unregistered_fallback_closed": sorted(d.isoformat() for d in PROVISIONAL_CLOSED)}
    gaps = [row["horizon"] for row in rows if row["level"] == "provisional"]
    return {
        "schema": "forward_settle_calendar_v1",
        "trade_date": trade_date.isoformat(),
        "entry_rule": ENTRY_RULE,
        "exit_rule": EXIT_RULE,
        "suspension_rule": "停牌不改日历结算日；无 bar 按 forward_score 的 skipped / 最新可用收盘 mark",
        "coverage": coverage,
        "coverage_gap": {f"{h}日": f"结算日落在 {row['settle_date'][:4]}（休市表未核实，"
                               "按 provisional 区间计数，官方表发布后重算）"
                        for h, row in zip(horizons, rows) if row["level"] == "provisional"},
        "rows": rows,
    }


def cross_check(start: date = CROSS_FROM, days: int = CROSS_DAYS,
                horizons: tuple[int, ...] = HORIZONS) -> dict:
    """与 paper_calendar 逐日对账；返回 {"checked", "diffs": [...]}。

    只在**已核实年份段**对账：paper_calendar 的 HOLIDAYS 只有 2027-01-01，
    2027 春节/清明/劳动/端午/中秋/国庆一概不认；config 那边的 2027 是 provisional 推算。
    两个口径在春节之后必然分叉，所以把信号日窗口收在 ``CROSS_UNTIL``，
    2027 段不做第三方对账（没有可比对象就老实说没有，不硬凑 0 差异）。
    """
    paper = _load_paper_calendar()
    expected_holidays = {date(2027, 1, 1)}
    if set(paper.HOLIDAYS) != expected_holidays:
        raise AssertionError(
            f"paper_calendar.HOLIDAYS 变了（{sorted(paper.HOLIDAYS)}），交叉验证假设失效，先核对口径")
    diffs: list[dict] = []
    checked = 0
    for offset in range(days):
        signal = start + timedelta(days=offset)
        if signal > CROSS_UNTIL:
            break
        if not _is_open(signal)[0]:
            continue
        checked += 1
        entry, _ = next_trading_day(signal)
        for horizon in horizons:
            mine = settlement(signal, horizon)["settle_date"]
            theirs = paper.nth_trading_day(entry, horizon - 1, apply_holidays=True).isoformat()
            if mine != theirs:
                diffs.append({"trade_date": signal.isoformat(), "horizon": horizon,
                              "ours": mine, "paper": theirs})
    return {"checked": checked, "diffs": diffs}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="首条 forward 快照的结算日历（只读，生成 json）")
    parser.add_argument("--date", default=None, help="信号日 YYYY-MM-DD；缺省=最近已收盘交易日")
    parser.add_argument("--out", default=str(DEFAULT_OUT), help="json 输出路径（缺省落 data/，不入库）")
    parser.add_argument("--json", action="store_true", help="把日历打到 stdout")
    parser.add_argument("--check-cross", action="store_true", help="只跑与 paper_calendar 的逐日对账")
    args = parser.parse_args(argv)

    if args.check_cross:
        result = cross_check()
        print(f"cross-check 信号日 {result['checked']} 个：差异 {len(result['diffs'])}")
        for diff in result["diffs"][:10]:
            print(f"  DIFF {diff}")
        return 0 if not result["diffs"] else 1

    trade_date = (date.fromisoformat(args.date) if args.date
                  else latest_completed_trading_day())
    if not _is_open(trade_date)[0]:
        print(f"CANNOT_RUN {trade_date} 不是交易日，信号日必须是交易日")
        return 2

    payload = calendar(trade_date)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(f"{payload['trade_date']} 入场 {payload['rows'][0]['entry_date']}")
        for row in payload["rows"]:
            print(f"  {row['horizon']:>2} 日结算 {row['settle_date']}（{row['level']}）")
        for key, why in payload["coverage_gap"].items():
            print(f"  WARN {key}: {why}")
        print(f"写好 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
