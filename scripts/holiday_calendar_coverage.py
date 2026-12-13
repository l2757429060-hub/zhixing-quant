#!/usr/bin/env python3
"""scripts/holiday_calendar_coverage.py — 休市表全年覆盖校验器（q-636）

只读 `config/trading_calendar.json`，回答三个问题（对应 2027 到期核验的前一半）：

1. 结构：每个年份的 `sources` 与 `closed_ranges` 是否成对、区间是否落在年内、是否
   逆序、是否有重复日期、是否有重叠区间；
2. 全年：`--require-years` 点名的年份，01-01~12-31 每一天都能判成「开市/休市」
   （年份没登记就是整年判不了），且七个法定节日（元旦/春节/清明/劳动/端午/中秋/国庆）
   的锚点日必须落在休市区间内——缺一天当场点名；
3. 到期：`--require-official 2027` 断言该年已从 provisional 换成官方 http(s) 来源
   并删掉 `provisional` 段。官方休市表发布后，跑这一条命令就能验「换没换、换得对不对」。

口径：

- 覆盖年 = `sources` 与 `closed_ranges` **同时**出现的年份（与
  `scripts/trading_calendar_coverage_gate.py` 同一口径：只有区间没有来源是数据没锚）；
- provisional = `provisional` 段登记，或来源以 `provisional://` 开头；
- 休市日只算区间里明确列出的日期；周末休市由 `utils/trading_calendar.py` 的规则隐式
  表达，不在本表重复登记；
- 法定节日锚点是公历定日；春节/端午/中秋用农历换算后的公历日，2027 取
  `scripts/trading_calendar_provisional.py` 的推算值（与 config 里的 basis 一致）。

用法::

    python scripts/holiday_calendar_coverage.py --years 2024,2025,2026,2027
    python scripts/holiday_calendar_coverage.py --require-years 2027 --json
    python scripts/holiday_calendar_coverage.py --require-official 2027   # 官方表发布后跑

退出码：0 全绿｜1 有 finding｜2 表读不了或参数不合法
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

#: 法定节日锚点（公历 MM-DD）。2024–2026 来自上交所官方休市表；
#: 2027 来自 scripts/trading_calendar_provisional.py 的农历推算（春节 02-06、端午 06-08、中秋 09-14）。
STATUTORY_ANCHORS: dict[int, dict[str, str]] = {
    2024: {"元旦": "01-01", "春节": "02-10", "清明": "04-04", "劳动节": "05-01",
           "端午": "06-10", "中秋": "09-17", "国庆": "10-01"},
    2025: {"元旦": "01-01", "春节": "01-29", "清明": "04-04", "劳动节": "05-01",
           "端午": "05-31", "中秋": "10-06", "国庆": "10-01"},
    2026: {"元旦": "01-01", "春节": "02-17", "清明": "04-05", "劳动节": "05-01",
           "端午": "06-19", "中秋": "09-25", "国庆": "10-01"},
    2027: {"元旦": "01-01", "春节": "02-06", "清明": "04-05", "劳动节": "05-01",
           "端午": "06-08", "中秋": "09-14", "国庆": "10-01"},
}

#: 一年工作日休市天数合理区间（实测 2024–2026 为 18–20 天）。
WEEKDAY_CLOSED_BAND = (8, 22)

_INFO_CODES = {"PROVISIONAL", "OFFICIAL_OK"}


def load_table(path: Path | str = DEFAULT_CALENDAR) -> dict[str, Any]:
    """解析交易日历，返回 sources/ranges/provisional/covered 四张视图。"""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    sources: dict[int, str] = {}
    for key, value in (raw.get("sources") or {}).items():
        try:
            year = int(str(key)[:4])
        except ValueError:
            raise ValueError(f"sources 年份非法：{key!r}")
        sources[year] = str(value)
    ranges: dict[int, list[list[str]]] = {}
    for key, spans in (raw.get("closed_ranges") or {}).items():
        try:
            year = int(str(key)[:4])
        except ValueError:
            raise ValueError(f"closed_ranges 年份非法：{key!r}")
        ranges[year] = [list(map(str, span)) for span in (spans or [])]
    declared = {int(str(k)[:4]) for k in (raw.get("provisional") or {})}
    provisional = {y for y in ranges
                   if y in declared or sources.get(y, "").startswith("provisional://")}
    covered = set(ranges) & set(sources)
    return {"raw": raw, "sources": sources, "ranges": ranges,
            "declared_provisional": declared, "provisional": provisional,
            "covered": covered}


def expand_year(year: int, spans: list[list[str]]) -> tuple[set[date], list[dict[str, str]], int]:
    """展开某年的休市区间，返回 (休市日集合, 结构问题, 工作日休市天数)。"""
    issues: list[dict[str, str]] = []
    intervals: list[tuple[date, date, int]] = []
    for idx, span in enumerate(spans):
        if not isinstance(span, (list, tuple)) or len(span) < 1:
            issues.append({"code": "RANGE_BAD_FORMAT",
                           "detail": f"第 {idx + 1} 段不是 [起, 止]：{span!r}"})
            continue
        start_s, end_s = str(span[0]), str(span[-1])
        try:
            start = date.fromisoformat(f"{year}-{start_s}")
            end = date.fromisoformat(f"{year}-{end_s}")
        except ValueError:
            issues.append({"code": "RANGE_BAD_DATE",
                           "detail": f"第 {idx + 1} 段日期非法：{start_s}~{end_s}"})
            continue
        if start.year != year or end.year != year:
            issues.append({"code": "RANGE_OUT_OF_YEAR",
                           "detail": f"第 {idx + 1} 段越出 {year} 年：{start_s}~{end_s}"})
            continue
        if end < start:
            issues.append({"code": "RANGE_REVERSED",
                           "detail": f"第 {idx + 1} 段逆序：{start_s}~{end_s}"})
            continue
        intervals.append((start, end, idx))

    ordered = sorted(intervals, key=lambda item: item[0])
    for (a1, b1, i1), (a2, b2, i2) in zip(ordered, ordered[1:]):
        if a2 <= b1:
            issues.append({"code": "OVERLAP",
                           "detail": f"第 {i1 + 1} 段 {a1}~{b1} 与第 {i2 + 1} 段 {a2}~{b2} 重叠"})

    closed: set[date] = set()
    duplicated: set[date] = set()
    for start, end, _ in intervals:
        day = start
        while day <= end:
            if day in closed:
                duplicated.add(day)
            closed.add(day)
            day += timedelta(days=1)
    for day in sorted(duplicated):
        issues.append({"code": "DUPLICATE_DATE",
                       "detail": f"{day.isoformat()} 在多个区间里重复登记"})

    weekday_closed = sum(1 for day in closed if day.weekday() < 5)
    return closed, issues, weekday_closed


def check_year(table: dict[str, Any], year: int,
               require_official: Sequence[int] = ()) -> dict[str, Any]:
    """校验单年：结构 + 全年可判定性 + 法定节日锚点 + 到期（官方替换）。"""
    issues: list[dict[str, str]] = []
    in_ranges = year in table["ranges"]
    in_sources = year in table["sources"]
    provisional = year in table["provisional"]
    covered = year in table["covered"]

    closed: set[date] = set()
    weekday_closed = 0
    if in_ranges:
        closed, struct_issues, weekday_closed = expand_year(year, table["ranges"][year])
        issues.extend(struct_issues)
    if not in_sources:
        issues.append({"code": "MISSING_SOURCE",
                       "detail": f"{year} 没有 sources 登记，休市区间无法复核"})
    if not in_ranges:
        issues.append({"code": "MISSING_RANGES",
                       "detail": f"{year} 没有 closed_ranges，整年判不了开市/休市"})

    uncovered: list[str] = []
    if covered:
        source = table["sources"][year]
        if not provisional and not source.startswith("http"):
            issues.append({"code": "SOURCE_NOT_URL",
                           "detail": f"{year} 声称已核实，来源却不是 URL：{source}"})
        if provisional:
            meta = (table["raw"].get("provisional") or {}).get(str(year))
            if isinstance(meta, dict):
                missing = [key for key in ("derived_at", "basis", "replace_by")
                           if not str(meta.get(key) or "").strip()]
                if missing:
                    issues.append({"code": "PROVISIONAL_META_INCOMPLETE",
                                   "detail": f"{year} provisional 缺少 {missing}"})
            issues.append({"code": "PROVISIONAL",
                           "detail": f"{year} 为推算表（{source}），非官方核实"})
        anchors = STATUTORY_ANCHORS.get(year) or {}
        for name, mmdd in anchors.items():
            day = date.fromisoformat(f"{year}-{mmdd}")
            if day not in closed:
                uncovered.append(day.isoformat())
                issues.append({"code": "ANCHOR_NOT_CLOSED",
                               "detail": f"{name} {day.isoformat()} 不在 {year} 休市区间内（缺这一天）"})
        low, high = WEEKDAY_CLOSED_BAND
        if anchors and not (low <= weekday_closed <= high):
            issues.append({"code": "WEEKDAY_CLOSED_OUT_OF_BAND",
                           "detail": f"{year} 工作日休市 {weekday_closed} 天，超出合理区间 {low}–{high}"})

    if year in set(require_official):
        if provisional:
            issues.append({"code": "STILL_PROVISIONAL",
                           "detail": f"{year} 仍是 provisional（来源 {table['sources'].get(year)}），"
                                     f"官方表未替换"})
        elif covered:
            issues.append({"code": "OFFICIAL_OK", "detail": f"{year} 已是官方来源"})

    total_days = (date(year, 12, 31) - date(year, 1, 1)).days + 1
    trading_days = None
    if covered:
        trading_days = sum(
            1 for offset in range(total_days)
            if (date(year, 1, 1) + timedelta(days=offset)).weekday() < 5
            and (date(year, 1, 1) + timedelta(days=offset)) not in closed)
    errors = [item for item in issues if item["code"] not in _INFO_CODES]
    return {
        "year": year, "in_sources": in_sources, "in_ranges": in_ranges,
        "covered": covered, "provisional": provisional,
        "closed_days": len(closed), "closed_weekdays": weekday_closed,
        "trading_days": trading_days,
        "unclassified_days": 0 if covered else total_days,
        "uncovered_days": uncovered,
        "issues": issues, "errors": [item["code"] for item in errors],
        "ok": not errors,
    }


def audit(table: dict[str, Any], years: Sequence[int], require_years: Sequence[int] = (),
          require_official: Sequence[int] = ()) -> dict[str, Any]:
    """对多年度跑覆盖校验，汇总 findings 与未覆盖日期。"""
    wanted = {int(y) for y in years} | {int(y) for y in require_years} | {int(y) for y in require_official}
    rows = [check_year(table, year, require_official) for year in sorted(wanted)]
    findings: list[dict[str, Any]] = []
    uncovered: list[str] = []
    for row in rows:
        for issue in row["issues"]:
            findings.append({"year": row["year"], **issue,
                             "severity": "info" if issue["code"] in _INFO_CODES else "error"})
        uncovered.extend(row["uncovered_days"])
    return {
        "ok": all(row["ok"] for row in rows),
        "years": rows,
        "findings": findings,
        "uncovered_days": uncovered,
        "provisional_years": sorted(row["year"] for row in rows if row["provisional"]),
    }


def _parse_years(text: str) -> list[int]:
    years: list[int] = []
    for token in (text or "").replace("，", ",").split(","):
        token = token.strip()
        if not token:
            continue
        try:
            years.append(int(token))
        except ValueError as exc:
            raise ValueError(f"年份不是整数：{token!r}") from exc
    return years


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="休市表全年覆盖校验（q-636，只读）")
    parser.add_argument("--calendar", default=str(DEFAULT_CALENDAR), help="交易日历 JSON 路径")
    parser.add_argument("--years", default="", help="逗号分隔；缺省=表里全部年份")
    parser.add_argument("--require-years", default="",
                        help="必须覆盖的年份；缺省=今年与明年")
    parser.add_argument("--require-official", default="",
                        help="必须是官方来源的年份（provisional 即判红，官方表发布后跑）")
    parser.add_argument("--json", action="store_true", help="机器可读输出")
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        table = load_table(args.calendar)
        years = _parse_years(args.years) or sorted(table["ranges"])
        require_years = _parse_years(args.require_years) or [date.today().year, date.today().year + 1]
        require_official = _parse_years(args.require_official)
        result = audit(table, years, require_years, require_official)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        print(f"CANNOT_RUN {type(exc).__name__}: {exc}")
        return 2

    if args.json:
        print(json.dumps(result, ensure_ascii=False, sort_keys=True))
        return 0 if result["ok"] else 1

    if result["ok"]:
        span = f"{result['years'][0]['year']}–{result['years'][-1]['year']}"
        print(f"OK {span} 结构检查通过（{len(result['years'])} 年）")
        for row in result["years"]:
            tag = " provisional" if row["provisional"] else ""
            print(f"  {row['year']}：休市 {row['closed_days']} 天（工作日 {row['closed_weekdays']}）"
                  f"/ 交易日 {row['trading_days']}{tag}")
        for info in result["provisional_years"]:
            print(f"INFO {info} 为推算表：官方休市表发布后整年替换，再跑 "
                  f"`python scripts/holiday_calendar_coverage.py --require-official {info}`")
        print("未覆盖日期：无")
        return 0

    for item in result["findings"]:
        if item["severity"] == "error":
            print(f"FAIL [{item['year']}] {item['code']} {item['detail']}")
    missing = [row["year"] for row in result["years"] if not row["covered"]]
    if missing:
        print(f"FAIL 整年无法判定：{'、'.join(str(y) for y in missing)}（缺 sources 或 closed_ranges）")
    print("未覆盖日期：" + ("、".join(result["uncovered_days"]) if result["uncovered_days"] else "无"))
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
