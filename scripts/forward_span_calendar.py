#!/usr/bin/env python3
"""scripts/forward_span_calendar.py — 半年（183 日历日）跨度的日历侧换算表（q-663）

口径（三条，写死在这里，报告只引用不复述）：

* **候选起点** = 从 ``--start``（缺省 2026-12-07）起、逐个交易日；起点本身必须是交易日，
  非交易日直接跳过并计数。候选一直排到「起点 + 183 日历日」的目标日仍落在
  ``config/trading_calendar.json`` 已覆盖年份之内为止，越界即停（不推算、不静默回退）。
* **目标日** = 起点 + 183 日历日（纯日历算术，先不看休市）。
* **首个可达成交易日** = 目标日当天或之后的第一个交易日（目标日本身是交易日则偏移 0）。
  ``wait_calendar_days`` = 该交易日与目标日之间的日历天数差。
* **间隔交易日数** = ``utils.trading_calendar.trading_days_between(start, first)``，
  即区间 **(start, first]** 内的交易日个数（不含起点、含落点）；另给
  ``span_inclusive = span + 1`` 供「两头都算」的读者对账。两种口径都在 CSV 里，
  主口径是前者，与 ``trading_days_between`` 逐行一致（脚本内还会用逐日枚举再核一遍，
  不一致直接非 0 退出）。

只读：本脚本不写 ``config/trading_calendar.json``，收尾时对文件做 sha256 前后比对，
变了就报错退出（防止未来有人在脚本里偷偷补日历）。

覆盖说明：2026 已核实；2027 在 config 里是 ``provisional``（官方休市表未发布，
推算来自 ``scripts/trading_calendar_provisional.py``）。183 天后几乎全部落进 2027，
所以每行都带 ``first_day_provenance`` 和 ``target_provenance``，报告顶部按整表口径
提示「2027 段只作预排，不得当已核实交易日签字」。2027 官方表发布后重跑即可。

用法::

    python scripts/forward_span_calendar.py
    python scripts/forward_span_calendar.py --start 2026-12-07 --days 183 --json
    python scripts/forward_span_calendar.py --out reports/x.csv --md reports/x.md

退出码：0 成功｜1 自检不一致/日历被改动｜2 参数或覆盖不可判定。
"""
from __future__ import annotations

import argparse
import csv
import hashlib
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
    trading_days_between,
    year_provenance,
)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

SPAN_DAYS = 183
DEFAULT_START = date(2026, 12, 7)
MAX_LOOKAHEAD = 45          # 目标日之后最多再找 45 个日历日；再远说明日历坏了
DEFAULT_CSV = ROOT / "reports" / "forward_span_calendar_2026.csv"
DEFAULT_MD = ROOT / "reports" / "forward_span_calendar_2026.md"
CALENDAR_PATH = ROOT / "config" / "trading_calendar.json"


class SpanCalendarError(RuntimeError):
    """口径无法成立（越界、自检不一致、日历被改动）。"""


def calendar_digest(path: Path = CALENDAR_PATH) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _provenance(day: date) -> str:
    level = year_provenance(day.year)
    if level is None:
        raise CalendarCoverageError(
            f"交易日历未覆盖 {day.year} 年（{day}），拒绝推算；先更新 config/trading_calendar.json")
    return level


def is_open(day: date) -> tuple[bool, str]:
    """(是否交易日, 该日所在年份的来源等级)。越界年份不兜底，直接抛。"""
    return bool(is_trading_day(day)), _provenance(day)


def first_trading_day_on_or_after(day: date, max_lookahead: int = MAX_LOOKAHEAD) -> tuple[date, int, str]:
    """``day`` 当天或之后第一个交易日；返回 (日期, 日历日偏移, 来源等级)。

    偏移超过 ``max_lookahead`` 仍找不到就抛错——不把「日历坏了」伪装成正常结果。
    """
    for offset in range(max_lookahead + 1):
        candidate = day + timedelta(days=offset)
        opened, level = is_open(candidate)
        if opened:
            return candidate, offset, level
    raise SpanCalendarError(f"{day} 之后 {max_lookahead} 个日历日内没有交易日，拒绝编造落点")


def count_trading_days_exclusive(start: date, end: date) -> int:
    """逐日枚举 (start, end] 的交易日个数；仅用于独立复核 ``trading_days_between``。"""
    total = 0
    day = start
    while day < end:
        day += timedelta(days=1)
        if is_open(day)[0]:
            total += 1
    return total


def span_row(start: date, days: int = SPAN_DAYS) -> dict:
    if not is_open(start)[0]:
        raise ValueError(f"候选起点必须是交易日: {start}")
    target = start + timedelta(days=days)
    target_open, target_level = is_open(target)
    first, wait, first_level = first_trading_day_on_or_after(target)
    span = trading_days_between(start, first)
    if span != count_trading_days_exclusive(start, first):
        raise SpanCalendarError(
            f"{start}: trading_days_between={span} 与逐日枚举不一致")
    return {
        "start_date": start.isoformat(),
        "target_date": target.isoformat(),
        "target_is_trading_day": int(target_open),
        "wait_calendar_days": wait,
        "first_trading_day": first.isoformat(),
        "span_trading_days": span,
        "span_inclusive": span + 1,
        "start_provenance": _provenance(start),
        "target_provenance": target_level,
        "first_day_provenance": first_level,
    }


def candidate_starts(start: date = DEFAULT_START, until: date | None = None,
                     days: int = SPAN_DAYS) -> tuple[list[date], date | None]:
    """从 ``start`` 起逐个交易日列候选；目标日越出日历覆盖年份即停。

    返回 (候选起点列表, 第一个越界而被排除的日期或 None)。
    """
    if not is_open(start)[0]:
        raise ValueError(f"--start 必须是交易日: {start}")
    rows: list[date] = []
    blocked: date | None = None
    day = start
    for _ in range(2000):  # 防御性上限：覆盖 2026–2027 足够
        target = day + timedelta(days=days)
        if year_provenance(target.year) is None:
            blocked = day
            break
        if until is not None and day > until:
            break
        if is_open(day)[0]:
            rows.append(day)
        day += timedelta(days=1)
    return rows, blocked


def build_table(start: date = DEFAULT_START, until: date | None = None,
                days: int = SPAN_DAYS) -> dict:
    starts, blocked = candidate_starts(start, until, days)
    rows = [span_row(day, days) for day in starts]
    spans = [row["span_trading_days"] for row in rows]
    waits = [row["wait_calendar_days"] for row in rows]
    return {
        "schema": "forward_span_calendar_v1",
        "span_days": days,
        "start": start.isoformat(),
        "until": until.isoformat() if until else None,
        "coverage": calendar_info(),
        "coverage_boundary": {
            "blocked_start": blocked.isoformat() if blocked else None,
            "reason": ("起点 + %d 日历日已越出日历覆盖年份" % days) if blocked else None,
        },
        "rows": rows,
        "summary": {
            "n_rows": len(rows),
            "first_start": rows[0]["start_date"] if rows else None,
            "last_start": rows[-1]["start_date"] if rows else None,
            "span_min": min(spans) if spans else None,
            "span_max": max(spans) if spans else None,
            "span_mean": round(sum(spans) / len(spans), 3) if spans else None,
            "target_on_trading_day": sum(row["target_is_trading_day"] for row in rows),
            "wait_distribution": {str(w): waits.count(w) for w in sorted(set(waits))},
            "provisional_rows": sum(1 for row in rows
                                    if "provisional" in (row["target_provenance"], row["first_day_provenance"])),
        },
    }


def write_csv(result: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["start_date", "target_date", "target_is_trading_day", "wait_calendar_days",
              "first_trading_day", "span_trading_days", "span_inclusive",
              "start_provenance", "target_provenance", "first_day_provenance"]
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(result["rows"])


def render_markdown(result: dict, csv_path: Path) -> str:
    summary = result["summary"]
    coverage = result["coverage"]
    provisional = coverage["provisional_years"]
    boundary = result["coverage_boundary"]
    lines = [
        "# 半年跨度日历侧换算表（183 日历日 → 首个可达成交易日）（q-663）",
        "",
        f"> 生成：候选起点 {summary['first_start']} ～ {summary['last_start']}，共 {summary['n_rows']} 个交易日；"
        f"逐行明细见 `{csv_path.name}`。本表只读 `utils.trading_calendar`，未改日历配置。",
        "",
        "## 口径",
        "",
        f"1. 起点：从 {result['start']} 起逐个交易日，起点本身必须是交易日；"
        f"候选排到「起点 + {result['span_days']} 日历日」仍落在已覆盖年份为止。",
        f"2. 目标日 = 起点 + {result['span_days']} 日历日（纯日历算术）。",
        "3. 落点 = 目标日当天或之后第一个交易日；`wait_calendar_days` 为落点与目标日的日历差。",
        "4. 间隔交易日数 = `utils.trading_calendar.trading_days_between(start, first)`，"
        "口径是 (start, first]（不含起点、含落点）；`span_inclusive = span + 1` 供两头都算的口径对账。",
        "",
        "## 覆盖与证据等级",
        "",
        f"- 已覆盖年份：{coverage['covered_years']}；其中 provisional（未核实）：{provisional}。"
        "2027 休市表按农历锚点与放假办法推算，官方表发布前**只作预排，不得当已核实交易日签字**。",
        f"- 整表 {summary['provisional_rows']}/{summary['n_rows']} 行的目标日或落点落在 provisional 年份；"
        "这一条不改数字，只限签字效力。",
        f"- 候选边界：{boundary['blocked_start'] or '无'}——{boundary['reason'] or '全部候选的目标日均在覆盖内'}。",
        "",
        "## 汇总",
        "",
        f"- 行数 {summary['n_rows']}；间隔交易日数 min/max/均值 = "
        f"{summary['span_min']}/{summary['span_max']}/{summary['span_mean']}。",
        f"- 目标日恰好是交易日（偏移 0）：{summary['target_on_trading_day']} 行；"
        f"其余 {summary['n_rows'] - summary['target_on_trading_day']} 行需顺延，"
        f"日历偏移分布 {summary['wait_distribution']}。",
        "",
        f"## 首尾样例（完整 {summary['n_rows']} 行见 CSV）",
        "",
        "| 起点 | 目标日(+183) | 目标日是交易日 | 顺延日历日 | 首个可达成交易日 | 间隔交易日数 | 含两端 | 落点等级 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in result["rows"][:5] + result["rows"][-3:]:
        lines.append(
            f"| {row['start_date']} | {row['target_date']} | {row['target_is_trading_day']} | "
            f"{row['wait_calendar_days']} | {row['first_trading_day']} | {row['span_trading_days']} | "
            f"{row['span_inclusive']} | {row['first_day_provenance']} |")
    lines += [
        "",
        "## 复核",
        "",
        "- 每一行的 `span_trading_days` 都同时经 `trading_days_between` 与逐日枚举两条路径计算，"
        "不一致脚本直接非 0 退出（本次运行 0 差异）。",
        "- 运行前后对 `config/trading_calendar.json` 做 sha256 比对，一致才落盘报告。",
        "",
        "复现：`python scripts/forward_span_calendar.py`；"
        "自检：`python -m pytest tests/test_forward_span_calendar.py -q`。",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="183 日历日跨度的首个交易日换算表（只读日历）")
    parser.add_argument("--start", default=DEFAULT_START.isoformat(), help="首个候选起点 YYYY-MM-DD（必须是交易日）")
    parser.add_argument("--days", type=int, default=SPAN_DAYS, help="跨度日历日数，缺省 183")
    parser.add_argument("--until", default=None, help="候选起点截止日 YYYY-MM-DD（含）")
    parser.add_argument("--out", default=str(DEFAULT_CSV), help="CSV 输出路径")
    parser.add_argument("--md", default=str(DEFAULT_MD), help="报告输出路径")
    parser.add_argument("--json", action="store_true", help="把汇总打到 stdout")
    args = parser.parse_args(argv)

    if args.days <= 0:
        print("BAD_ARGS --days 必须为正整数", file=sys.stderr)
        return 2
    start = date.fromisoformat(args.start)
    until = date.fromisoformat(args.until) if args.until else None
    digest_before = calendar_digest()
    try:
        result = build_table(start, until, args.days)
    except (CalendarCoverageError, ValueError, SpanCalendarError) as exc:
        print(f"CANNOT_RUN {exc}", file=sys.stderr)
        return 2
    if calendar_digest() != digest_before:
        print("CALENDAR_MUTATED 运行期间 config/trading_calendar.json 被改动", file=sys.stderr)
        return 1
    if not result["rows"]:
        print("CANNOT_RUN 没有候选起点", file=sys.stderr)
        return 2

    csv_path = Path(args.out)
    write_csv(result, csv_path)
    md_path = Path(args.md)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(render_markdown(result, csv_path), encoding="utf-8")

    summary = result["summary"]
    if args.json:
        print(json.dumps({"summary": summary, "coverage": result["coverage"],
                          "coverage_boundary": result["coverage_boundary"]},
                         ensure_ascii=False, indent=2))
    else:
        print(f"候选起点 {summary['first_start']} ~ {summary['last_start']} 共 {summary['n_rows']} 行")
        print(f"间隔交易日数 min/max/均值 {summary['span_min']}/{summary['span_max']}/{summary['span_mean']}")
        print(f"目标日即交易日 {summary['target_on_trading_day']} 行；顺延分布 {summary['wait_distribution']}")
        print(f"provisional 行 {summary['provisional_rows']}/{summary['n_rows']}"
              f"（2027 官方休市表未发布，只作预排）")
        print(f"写好 {csv_path} / {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
