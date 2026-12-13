"""scripts/trading_calendar_coverage_gate.py — 结算日越界哨兵（q-350）

背景：20 个交易日持有期，建仓日落在年末时结算日会跨到下一年。`config/trading_calendar.json`
按年给官方休市区间（`sources` + `closed_ranges`），只覆盖已有公告的年份。跨到未覆盖年份后，
任何按「周末休市」近似的日历都能静默跑完——结果看着正常，实际把 2027 年的春节/国庆
当成了交易日。这类越界必须在结算日算出后当场判死，不许 provisional 推进。

本脚本只回答一件事：给定 `trade_date` 与 `holding_days`（交易日数），结算日所在年份
是否在日历覆盖内。越界 → rc=1 并点名缺哪年；覆盖内 → rc=0。只读 config，不改日历文件。

口径（写死，避免各处再抄一份）：

- 覆盖年 = `sources` 与 `closed_ranges` **同时**出现的年份；只有休市区间、没有官方来源
  不算覆盖（来源是可复核的锚，区间是数据）；
- **未核实年** = 覆盖年里登记在 `provisional`（或来源带 `provisional://` 前缀）的年份。
  这类年份算「已覆盖」，结算日不再判死，但输出必须带 `provisional` 标记（q-405：
  2027 官方表未发布，按农历锚点推算，闸门只管到「不许当成已核实」为止）；
- 结算日 = 建仓日之后第 `holding_days` 个交易日（不含建仓日）；
- 建仓日若落在非交易日（周末/休市），顺延到下一个交易日，并在输出里写明顺延；
- 计数在覆盖年内按休市表走；越过覆盖年末端后按「周末休市」近似继续数——近似本身
  不报错，越界由结算日年份判定（要拦的是「拿没登记的年份当已知」这件事）。

用法：

```
python scripts/trading_calendar_coverage_gate.py --trade-date 2026-11-20
python scripts/trading_calendar_coverage_gate.py --trade-date 2026-12-15 --holding-days 20
python scripts/trading_calendar_coverage_gate.py --trade-date 2026-12-15 --json
```
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CALENDAR = ROOT / "config" / "trading_calendar.json"

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def load_calendar(path: Path) -> dict[str, Any]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    sources = {str(y): str(v) for y, v in (raw.get("sources") or {}).items()}
    ranges = raw.get("closed_ranges") or {}
    covered = {int(y) for y in ranges if str(y) in sources}
    #: 未核实年份：显式登记在 ``provisional``，或来源带 ``provisional://`` 前缀。
    #: 两种写法都认，是为了不让「标了 provisional 却漏登记」静默混进覆盖年。
    declared = {int(y) for y in (raw.get("provisional") or {})}
    provisional = {y for y in covered
                   if y in declared or sources[str(y)].startswith("provisional://")}
    closed: dict[int, set[date]] = {}
    for year, spans in ranges.items():
        y = int(year)
        days: set[date] = set()
        for span in spans or []:
            start, end = str(span[0]), str(span[-1])
            a = date.fromisoformat(f"{y}-{start}")
            b = date.fromisoformat(f"{y}-{end}")
            if b < a:
                raise ValueError(f"{y} 休市区间反向：{span}")
            for n in range((b - a).days + 1):
                days.add(a + timedelta(days=n))
        closed[y] = days
    if not covered:
        raise ValueError(f"{path} 没有任何同时具备 sources 与 closed_ranges 的年份")
    return {"covered": covered, "closed": closed, "last_covered": max(covered),
            "provisional": provisional,
            "basis": {y: (raw.get("provisional") or {}).get(str(y)) or {} for y in provisional}}


def is_trading_day(day: date, closed: dict[int, set[date]]) -> bool:
    return day.weekday() < 5 and day not in closed.get(day.year, set())


def next_trading_day(day: date, closed: dict[int, set[date]]) -> date:
    probe = day
    for _ in range(400):
        if is_trading_day(probe, closed):
            return probe
        probe += timedelta(days=1)
    raise ValueError(f"{day} 之后 400 天内找不到交易日，日历可疑")


def settlement_date(entry: date, holding_days: int, closed: dict[int, set[date]]) -> date:
    """建仓日之后第 holding_days 个交易日（不含建仓日）。"""
    if holding_days < 1:
        raise ValueError("holding_days 必须 >=1")
    probe, counted = entry, 0
    for _ in range(holding_days * 4 + 60):
        probe += timedelta(days=1)
        if is_trading_day(probe, closed):
            counted += 1
            if counted == holding_days:
                return probe
    raise ValueError(f"建仓日 {entry} 之后数不到 {holding_days} 个交易日")


def check(trade_date: str, holding_days: int, calendar_path: Path | str = DEFAULT_CALENDAR) -> dict[str, Any]:
    cal = load_calendar(Path(calendar_path))
    entry = date.fromisoformat(str(trade_date))
    adjusted = next_trading_day(entry, cal["closed"])
    settle = settlement_date(adjusted, int(holding_days), cal["closed"])
    covered = sorted(cal["covered"])
    missing = sorted({y for y in range(entry.year, settle.year + 1) if y not in cal["covered"]})
    provisional = sorted({y for y in range(entry.year, settle.year + 1)
                          if y in cal.get("provisional", set())})
    return {
        "trade_date": entry.isoformat(),
        "entry": adjusted.isoformat(),
        "entry_adjusted": adjusted != entry,
        "holding_days": int(holding_days),
        "settle": settle.isoformat(),
        "settle_year": settle.year,
        "covered_years": covered,
        "missing_years": missing,
        "provisional_years": provisional,
        "provisional": bool(provisional),
        "ok": not missing,
    }


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="结算日越界哨兵：结算日年份不在交易日历覆盖内即 FAIL（q-350）")
    p.add_argument("--trade-date", required=True, help="建仓日 YYYY-MM-DD")
    p.add_argument("--holding-days", type=int, default=20, help="持有交易日数（默认 20）")
    p.add_argument("--calendar", default=str(DEFAULT_CALENDAR), help="交易日历 JSON 路径")
    p.add_argument("--json", action="store_true", help="机器可读输出")
    args = p.parse_args(list(argv) if argv is not None else None)

    try:
        res = check(args.trade_date, args.holding_days, args.calendar)
    except FileNotFoundError:
        print(f"CANNOT_RUN 找不到交易日历：{args.calendar}")
        return 2
    except (ValueError, json.JSONDecodeError) as exc:
        print(f"CANNOT_RUN 日历/参数不合法：{exc}")
        return 2

    if args.json:
        print(json.dumps(res, ensure_ascii=False, sort_keys=True))
    else:
        span = f"{res['covered_years'][0]}–{res['covered_years'][-1]}" if res["covered_years"] else "无"
        note = f"（建仓日非交易日，已顺延 {res['trade_date']} → {res['entry']}）" if res["entry_adjusted"] else ""
        if res["ok"] and res["provisional"]:
            years = "、".join(str(y) for y in res["provisional_years"])
            print(f"OK(provisional) 建仓 {res['entry']}{note} + {res['holding_days']} 交易日 → 结算 {res['settle']}，"
                  f"年份 {res['settle_year']} 在覆盖内（{span}），但 {years} 年休市安排未核实："
                  f"结算日只作预排，官方表发布后必须整年替换 config 并重算")
            return 0
        if res["ok"]:
            print(f"OK 建仓 {res['entry']}{note} + {res['holding_days']} 交易日 → 结算 {res['settle']}，"
                  f"年份 {res['settle_year']} 在覆盖内（{span}）")
            return 0
        miss = "、".join(str(y) for y in res["missing_years"])
        print(f"FAIL 建仓 {res['entry']}{note} + {res['holding_days']} 交易日 → 结算 {res['settle']}，"
              f"年份 {res['settle_year']} 超出交易日历覆盖（{span}），缺 {miss} 年休市安排——"
              f"不许 provisional 推进，先补 config/trading_calendar.json 的官方来源与休市区间")
        return 1
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
