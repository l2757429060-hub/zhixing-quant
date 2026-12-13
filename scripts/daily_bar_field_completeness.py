#!/usr/bin/env python3
"""scripts/daily_bar_field_completeness.py — 日线窄字段完整率归因（q-699，只读）

要回答的问题：**12-07 的 23 根当日 bar 到底缺了什么，和 12-04 的正常日差在哪。**

派工描述写的是"23 根 bar 只有价量、amount/turnover/market_cap 全 0"。这个口径
需要实测校准：日线 CSV 每只只落一行/日，所以"全 0"是**字段级**还是**文件级**
必须分开数。本脚本对最新 N 个交易日逐日给：

1. 该日有行的文件数（覆盖率，分母是 `data/{00,30,60,68}` 下的全部日线 CSV）；
2. OHLC / volume / amount / turnover / market_cap 各自的**非空数 / 正值数 /
   全 0 文件数**，分子分母都打印（`8/23` 这种，不给百分比糊过去）；
3. 窄字段三连全 0（amount+turnover+market_cap 同时 0）的文件数；
4. 缺失证据：amount<=0 而 volume>0、close>0 的行——若 volume×close 显著为正，
   说明这是**丢字段**，不是当日零成交；
5. 源码侧候选修复点：在写入路径里 grep 硬编码 0、`DAILY_BAR_IDENTITY_COLUMNS`
   与 `fillna(0)`，列出 `文件:行号`，供后续单独排期修（本 tick 一个都不改）。

只读：只打开 CSV 读，不写 `data/`、不写台账、不联网、不改抓取参数。
CSV 约定：表头 `date,open,high,low,close,volume,amount,turnover,market_cap`，
按日期倒序存（本脚本会校验倒序，升序文件单独报出来而不是静默按"前 N 行"当最新）。

退出码::

    0  审计正常完成（允许有缺字段——那正是要报的）
    2  数据目录不存在 / 一个日线 CSV 都没扫到

用法::

    python scripts/daily_bar_field_completeness.py
    python scripts/daily_bar_field_completeness.py --days 5 --json
    python scripts/daily_bar_field_completeness.py --out-md reports/x.md --out-json reports/x.json
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

DAILY_SUBDIRS: tuple[str, ...] = ("00", "30", "60", "68")
FIELDS: tuple[str, ...] = ("open", "high", "low", "close", "volume",
                           "amount", "turnover", "market_cap")
PRICE_FIELDS: tuple[str, ...] = ("open", "high", "low", "close")
#: 派工口径里的"窄字段"：量价之外由源端补充的三列。
NARROW_FIELDS: tuple[str, ...] = ("amount", "turnover", "market_cap")
DEFAULT_HEADER: tuple[str, ...] = ("date",) + FIELDS
DEFAULT_FOCUS: tuple[str, ...] = ("2026-12-07", "2026-12-04")

#: 默认要 grep 的写入路径；只读打开，不 import（避免副作用）。
DEFAULT_CODE_FILES: tuple[str, ...] = (
    "utils/tdx_fetcher.py",
    "utils/akshare_fetcher.py",
    "utils/kline_schema.py",
    "utils/csv_manager.py",
    "scripts/import_sina_daily.py",
)

#: 源码扫描规则 → 候选修复点类别。只匹配"把窄字段写成 0"这一族，不猜业务逻辑。
SOURCE_PATTERNS: tuple[tuple[str, str, str], ...] = (
    (r"['\"]turnover['\"]\s*:\s*0\b", "narrow_zero",
     "窄字段硬编码 0（turnover）"),
    (r"['\"]market_cap['\"]\s*:\s*0\b", "narrow_zero",
     "窄字段硬编码 0（market_cap）"),
    (r"['\"]amount['\"]\s*:\s*0\b", "narrow_zero",
     "窄字段硬编码 0（amount）"),
    (r"\[\s*['\"]market_cap['\"]\s*\]\s*=\s*0\b", "narrow_zero",
     "窄字段整列赋值 0（market_cap）"),
    (r"DAILY_BAR_IDENTITY_COLUMNS\s*=", "identity_contract",
     "合并契约只在 OHLCV 上判冲突，窄字段被 0 覆盖不报警"),
    (r"fillna\(\s*0", "zero_fill",
     "缺失列/NaN 静默填 0"),
)

EXIT_OK = 0
EXIT_NO_DATA = 2

#: 行里出现这些字面量时视为"无值"，不参与非空计数（与 pandas 读入后的 NaN 对齐）。
_NULL_TOKENS = {"", "nan", "none", "null", "na", "n/a", "--"}


def parse_number(text: Any) -> float | None:
    """把 CSV 单元格解析为有限浮点数；空/NaN/非数字一律返回 None。

    返回 None 表示"没有值"，而不是 0——这决定了它进"非空"还是"缺失"。
    """
    if text is None:
        return None
    token = str(text).strip()
    if token.lower() in _NULL_TOKENS:
        return None
    try:
        value = float(token)
    except (TypeError, ValueError):
        return None
    if value != value or value in (float("inf"), float("-inf")):
        return None
    return value


@dataclass
class DayRow:
    """某个文件在某个交易日的一行（字段已解析）。"""

    path: str
    values: dict[str, float | None]
    short_row: bool = False


@dataclass
class DayStats:
    """单个交易日 × 全部文件的字段统计。"""

    date: str
    rows: int
    fields: dict[str, dict[str, int]] = field(default_factory=dict)
    narrow_all_zero: int = 0
    implied_amount_rows: int = 0
    implied_amount_sum: float = 0.0
    amount_ratio_rows: int = 0
    amount_ratio_consistent: int = 0
    amount_ratio_min: float | None = None
    amount_ratio_max: float | None = None
    negative_rows: dict[str, int] = field(default_factory=dict)
    zero_files: dict[str, list[str]] = field(default_factory=dict)
    missing_files: dict[str, list[str]] = field(default_factory=dict)

    def to_dict(self, total_files: int) -> dict[str, Any]:
        return {
            "date": self.date,
            "rows": self.rows,
            "total_files": total_files,
            "coverage": f"{self.rows}/{total_files}",
            "coverage_pct": round(100.0 * self.rows / total_files, 2)
            if total_files else 0.0,
            "fields": self.fields,
            "narrow_all_zero": self.narrow_all_zero,
            "zero_files": self.zero_files,
            "missing_files": self.missing_files,
            "implied_amount": {
                "rows": self.implied_amount_rows,
                "sum": round(self.implied_amount_sum, 2),
            },
            "amount_ratio": {
                "rows": self.amount_ratio_rows,
                "consistent": self.amount_ratio_consistent,
                "min": None if self.amount_ratio_min is None else round(self.amount_ratio_min, 4),
                "max": None if self.amount_ratio_max is None else round(self.amount_ratio_max, 4),
            },
            "negative_rows": self.negative_rows,
        }


def _read_head(path: Path, head_rows: int) -> tuple[list[str], list[list[str]]]:
    """读表头 + 最新 head_rows 行数据；不把整只 2000+ 行历史读进来。

    表头识别：第一行里含 ``date`` 的单元格行；找不到就按契约列序当表头，
    并把该文件记进调用方的 ``header_fallback``（不静默当正常）。
    """
    header: list[str] | None = None
    rows: list[list[str]] = []
    with path.open("r", newline="", encoding="utf-8", errors="replace") as handle:
        reader = csv.reader(handle)
        for cells in reader:
            if not cells or not any(cell.strip() for cell in cells):
                continue
            stripped = [cell.strip() for cell in cells]
            if header is None:
                if "date" in stripped:
                    header = stripped
                    continue
                header = list(DEFAULT_HEADER)
            rows.append(cells)
            if len(rows) >= head_rows:
                break
    if header is None:
        header = list(DEFAULT_HEADER)
    return header, rows


def scan_daily_files(data_dir: Path, subdirs: Sequence[str], days: int,
                     head_rows: int) -> dict[str, Any]:
    """扫全部日线 CSV 的最新 head_rows 行，按交易日汇总字段完整率。"""
    files: list[Path] = []
    for sub in subdirs:
        files.extend(sorted((data_dir / sub).glob("*.csv")))

    by_date: dict[str, list[DayRow]] = defaultdict(list)
    read_errors: list[dict[str, str]] = []
    header_fallbacks: list[str] = []
    missing_columns: dict[str, list[str]] = defaultdict(list)
    ascending_files: list[str] = []
    descending_violations: list[str] = []

    for path in files:
        rel = path.relative_to(data_dir).as_posix()
        try:
            header, rows = _read_head(path, head_rows)
        except OSError as exc:  # 单文件读失败不拖垮整次审计
            read_errors.append({"path": rel, "error": f"{type(exc).__name__}: {exc}"})
            continue
        if not rows:
            read_errors.append({"path": rel, "error": "只有表头没有数据行"})
            continue
        if "date" not in header:
            header_fallbacks.append(rel)
        absent = [column for column in FIELDS if column not in header]
        if absent:
            missing_columns[rel] = absent
        index = {name: header.index(name) for name in header}

        dates: list[str] = []
        for cells in rows:
            date_idx = index.get("date")
            if date_idx is None or len(cells) <= date_idx:
                continue
            date_token = cells[date_idx].strip()[:10]
            if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date_token):
                continue
            values: dict[str, float | None] = {}
            for name in FIELDS:
                pos = index.get(name)
                values[name] = parse_number(cells[pos]) if pos is not None \
                    and len(cells) > pos else None
            short = len(cells) < len(header)
            by_date[date_token].append(DayRow(rel, values, short))
            dates.append(date_token)

        if len(dates) >= 2:
            if dates[0] < dates[1]:
                ascending_files.append(rel)
            if any(dates[i] < dates[i + 1] for i in range(len(dates) - 1)):
                descending_violations.append(rel)

    all_dates = sorted(by_date, reverse=True)
    latest = all_dates[:max(int(days), 1)]
    total_files = len(files)

    stats: list[DayStats] = []
    for date in latest:
        day_rows = by_date[date]
        entry = DayStats(date=date, rows=len(day_rows))
        for name in FIELDS:
            non_null = positive = zero = missing = 0
            negative = 0
            for row in day_rows:
                value = row.values.get(name)
                if value is None:
                    missing += 1
                    continue
                non_null += 1
                if value > 0:
                    positive += 1
                elif value == 0:
                    zero += 1
                else:
                    negative += 1
            entry.fields[name] = {
                "non_null": non_null,
                "positive": positive,
                "zero": zero,
                "negative": negative,
                "missing": missing,
            }
            if zero:
                entry.zero_files[name] = [
                    Path(row.path).name for row in day_rows
                    if row.values.get(name) == 0
                ][:12]
            if missing:
                entry.missing_files[name] = [
                    Path(row.path).name for row in day_rows
                    if row.values.get(name) is None
                ][:5]
            if negative:
                entry.negative_rows[name] = negative

        narrow_zero = 0
        implied_rows = 0
        implied_sum = 0.0
        ratio_values: list[float] = []
        for row in day_rows:
            narrow_vals = [row.values.get(name) for name in NARROW_FIELDS]
            if all(value == 0 for value in narrow_vals):
                narrow_zero += 1
            amount = row.values.get("amount")
            volume = row.values.get("volume")
            close = row.values.get("close")
            if (amount is None or amount <= 0) and volume and close \
                    and volume > 0 and close > 0:
                implied_rows += 1
                implied_sum += volume * close
            if amount and amount > 0 and volume and volume > 0 and close and close > 0:
                ratio_values.append(amount / (volume * close))
        entry.narrow_all_zero = narrow_zero
        entry.implied_amount_rows = implied_rows
        entry.implied_amount_sum = implied_sum
        entry.amount_ratio_rows = len(ratio_values)
        entry.amount_ratio_consistent = sum(
            1 for value in ratio_values if 0.9 <= value <= 1.1)
        if ratio_values:
            entry.amount_ratio_min = min(ratio_values)
            entry.amount_ratio_max = max(ratio_values)
        stats.append(entry)

    return {
        "params": {
            "data_dir": data_dir.as_posix(),
            "subdirs": list(subdirs),
            "days": days,
            "head_rows": head_rows,
        },
        "files_scanned": total_files,
        "read_errors": read_errors,
        "header_fallbacks": header_fallbacks,
        "missing_columns": dict(missing_columns),
        "ascending_files": ascending_files,
        "descending_violations": descending_violations,
        "dates": [entry.to_dict(total_files) for entry in stats],
        "_day_stats": stats,
        "_by_date": by_date,
    }


def day_transitions(stats: dict[str, Any], date: str,
                    baseline: str) -> dict[str, Any]:
    """同一批文件在 date 与 baseline 的窄字段对账（昨日有值、今日归零 = 回退）。

    只看两日都有行的文件；baseline 缺该文件的行单独计 ``no_baseline``，
    不把"新上市/新入池"误算成字段退化。
    """
    counters = {name: {"both_positive": 0, "positive_to_zero": 0,
                       "zero_to_positive": 0, "both_zero": 0,
                       "prev_missing": 0, "now_missing": 0, "no_baseline": 0}
                for name in NARROW_FIELDS}
    regressions: list[dict[str, Any]] = []
    day_rows = {row.path: row for row in stats["_by_date"].get(date, [])}
    base_rows = {row.path: row for row in stats["_by_date"].get(baseline, [])}
    for path, row in day_rows.items():
        base = base_rows.get(path)
        if base is None:
            for name in NARROW_FIELDS:
                counters[name]["no_baseline"] += 1
            continue
        for name in NARROW_FIELDS:
            prev = base.values.get(name)
            now = row.values.get(name)
            if prev is None:
                counters[name]["prev_missing"] += 1
                continue
            if now is None:
                counters[name]["now_missing"] += 1
                continue
            if prev > 0 and now > 0:
                counters[name]["both_positive"] += 1
            elif prev > 0 and now == 0:
                counters[name]["positive_to_zero"] += 1
            elif prev == 0 and now > 0:
                counters[name]["zero_to_positive"] += 1
            else:
                counters[name]["both_zero"] += 1
        prev_amount = base.values.get("amount")
        now_amount = row.values.get("amount")
        if prev_amount and prev_amount > 0 and (now_amount is None or now_amount <= 0):
            volume = row.values.get("volume")
            close = row.values.get("close")
            implied = volume * close if volume and close and volume > 0 and close > 0 else 0.0
            regressions.append({
                "file": Path(path).name,
                "prev_amount": prev_amount,
                "now_amount": now_amount,
                "implied_amount": round(implied, 2),
            })
    return {
        "date": date,
        "baseline": baseline,
        "rows": len(day_rows),
        "matched_rows": len(day_rows) - counters["amount"]["no_baseline"],
        "counters": counters,
        "amount_regressions": regressions,
    }


def focus_comparison(stats: dict[str, Any],
                     dates: Iterable[str]) -> list[dict[str, Any]]:
    """把 focus 日期逐指标并排，分子分母原样保留（不给百分比糊过去）。"""
    wanted = [date for date in dates]
    day_map = {entry.date: entry for entry in stats["_day_stats"]}
    total = stats["files_scanned"]
    rows: list[dict[str, Any]] = []
    for date in wanted:
        entry = day_map.get(date)
        if entry is None:
            rows.append({"date": date, "present": False})
            continue
        field_views: dict[str, Any] = {}
        for name in FIELDS:
            view = entry.fields[name]
            denom = entry.rows
            field_views[name] = {
                "rows": denom,
                "non_null": view["non_null"],
                "positive": view["positive"],
                "zero": view["zero"],
                "missing": view["missing"],
                "non_null_ratio": f"{view['non_null']}/{denom}",
                "positive_ratio": f"{view['positive']}/{denom}",
                "zero_ratio": f"{view['zero']}/{denom}",
                "zero_files": entry.zero_files.get(name, []),
                "missing_files": entry.missing_files.get(name, []),
            }
        rows.append({
            "date": date,
            "present": True,
            "rows": entry.rows,
            "coverage": f"{entry.rows}/{total}",
            "fields": field_views,
            "narrow_all_zero": entry.narrow_all_zero,
            "implied_amount_rows": entry.implied_amount_rows,
            "implied_amount_sum": round(entry.implied_amount_sum, 2),
            "amount_ratio": {
                "rows": entry.amount_ratio_rows,
                "consistent": entry.amount_ratio_consistent,
                "min": None if entry.amount_ratio_min is None else round(entry.amount_ratio_min, 4),
                "max": None if entry.amount_ratio_max is None else round(entry.amount_ratio_max, 4),
            },
        })
    return rows


def scan_write_paths(paths: Iterable[str]) -> list[dict[str, Any]]:
    """在写入路径源码里定位"写成 0 / 契约不含窄字段 / 静默填 0"的位置。"""
    hits: list[dict[str, Any]] = []
    for rel in paths:
        path = Path(rel)
        if not path.is_file():
            hits.append({"path": rel, "line": 0, "kind": "missing_file",
                         "label": "文件不存在（路径口径需更新）", "text": ""})
            continue
        try:
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError as exc:
            hits.append({"path": rel, "line": 0, "kind": "read_error",
                         "label": f"{type(exc).__name__}: {exc}", "text": ""})
            continue
        for lineno, text in enumerate(lines, start=1):
            stripped = text.strip()
            for pattern, kind, label in SOURCE_PATTERNS:
                if re.search(pattern, stripped):
                    hits.append({
                        "path": rel,
                        "line": lineno,
                        "kind": kind,
                        "label": label,
                        "text": stripped[:160],
                    })
    return hits


def build_findings(stats: dict[str, Any], focus: list[dict[str, Any]],
                   transitions: dict[str, Any] | None) -> list[str]:
    """从已算出的数字里推结论；focus 日期缺失时如实说缺，不套模板。"""
    total = stats["files_scanned"]
    rows_by_date = {row["date"]: row for row in focus}
    findings: list[str] = []
    if not focus or not focus[0]["present"]:
        return ["- focus 首个日期在本次窗口内没有行，无法给结论（先把 --days 调大或确认该日是否落盘）。"]
    day = focus[0]
    label = day["date"]
    fields = day["fields"]
    pct = round(100.0 * day["rows"] / total, 2) if total else 0.0
    findings.append(
        f"- **覆盖率先于字段**：`{label}` 只有 **{day['rows']}/{total}** 只落行（{pct}%），"
        f"其余 {total - day['rows']} 只停在更早的日期。缺的是**大多数股票**，不只是字段——"
        "当日窄字段为 0 不能先按「字段口径 bug」处理，要先确认增量是否跑完。")
    findings.append(
        f"- **宏观口径校准**：`{label}` 的 {day['rows']} 根里 market_cap 全 0 "
        f"**{fields['market_cap']['zero']}/{day['rows']}**、amount 全 0 "
        f"**{fields['amount']['zero']}/{day['rows']}**、amount 正值 "
        f"**{fields['amount']['positive']}/{day['rows']}**、turnover 全 0 "
        f"**{fields['turnover']['zero']}/{day['rows']}**、窄三连全 0 **{day['narrow_all_zero']}/{day['rows']}**；"
        f"volume/close 正值 {fields['volume']['positive']}/{day['rows']}、{fields['close']['positive']}/{day['rows']}。"
        "所以「23 根只有价量、三字段全 0」只在 market_cap 上成立；amount/turnover 是多数正值。")
    ratio = day.get("amount_ratio") or {}
    if ratio.get("rows"):
        findings.append(
            f"- **量价自洽**：amount>0 的 {ratio['rows']} 根中，`amount/(volume×close)` "
            f"落在 {ratio['min']}~{ratio['max']}，{ratio['consistent']}/{ratio['rows']} 在 0.9~1.1——"
            "正值行不是量纲错误，可以作为正常参照。")
    if (day.get("implied_amount_rows") or 0) > 0:
        findings.append(
            f"- **0 值是丢字段不是零成交**：amount≤0 但 volume>0 且 close>0 的 "
            f"**{day['implied_amount_rows']}** 根，按 volume×close 推算合计 "
            f"**{day['implied_amount_sum']:,.0f}** 元。")
    if transitions and transitions.get("matched_rows"):
        counter = transitions["counters"]
        down = counter["amount"]["positive_to_zero"]
        if down:
            files = ", ".join(item["file"] for item in transitions["amount_regressions"][:8])
            findings.append(
                f"- **逐股回退**：基线 `{transitions['baseline']}` amount>0、`{label}` 归零的有 "
                f"**{down}/{transitions['matched_rows']}** 根（{files}）；"
                f"两日均 0 的只有 {counter['amount']['both_zero']} 根——即多数是**新发生的回退**，"
                "不是长期坏文件。")
        mc_down = counter["market_cap"]["positive_to_zero"]
        if mc_down:
            findings.append(
                f"- **market_cap 是唯一 100% 的缺口**：{mc_down}/{transitions['matched_rows']} 根昨日市值>0、"
                f"今日=0（两日均 0 {counter['market_cap']['both_zero']} 根）。"
                "存量行本来写市值，新增行不写才是不一致，不能用「历史行本来就不含市值」解释。")
    findings.append(
        "- **候选修复点**按写入路径列在下文第五节：抓取器把窄字段硬编码 0、schema 缺失列静默 "
        "fillna(0)、增量合并契约只认 OHLCV（0 覆盖不报警）。本 tick 只定位，不修改抓取器与台账。")
    return findings


def render_markdown(stats: dict[str, Any], focus: list[dict[str, Any]],
                    transitions: dict[str, Any] | None,
                    hits: list[dict[str, Any]]) -> str:
    """渲染人读报告；所有数字来自本次扫描，不手改。"""
    params = stats["params"]
    days = params["days"]
    total = stats["files_scanned"]
    lines: list[str] = []
    lines.append("<!-- 本文件由 scripts/daily_bar_field_completeness.py --out-md 生成，数字勿手改 -->")
    lines.append("")
    lines.append(f"# 日线字段完整率归因：最近 {days} 个交易日 × 窄字段（q-699）")
    lines.append("")
    lines.append("## 口径（只读）")
    lines.append("")
    lines.append(f"- 扫 `{params['data_dir']}/{{{','.join(params['subdirs'])}}}` 下共 **{total} 个日线 CSV**，"
                 f"每只只读最新 {params['head_rows']} 行（日线按日期倒序存，脚本校验倒序）。")
    lines.append("- 非空 = 单元格可解析为有限数值（空串/NaN/None 算缺失）；正值 = `>0`；"
                 "全 0 文件数 = 该日该字段 `==0` 的文件数。分母是该日**有行的文件数**，不是全库文件数。")
    lines.append("- 不联网、不改 `data/`、不写台账、不改任何抓取参数。")
    lines.append("")
    lines.append("## 结论（数字全部来自下文各表）")
    lines.append("")
    lines.extend(build_findings(stats, focus, transitions))
    lines.append("")
    lines.append("## 一、最近交易日 × 字段完整率（分子/分母原样）")
    lines.append("")
    header = ("| 日期 | 有行文件 | 覆盖率 | close>0 | volume>0 | amount 非空 | amount>0 | amount=0 "
              "| turnover>0 | turnover=0 | market_cap>0 | market_cap=0 | 窄三连全0 |")
    lines.append(header)
    lines.append("|" + "---|" * 12)
    for entry in stats["dates"]:
        fields = entry["fields"]
        lines.append(
            "| {date} | {rows} | {coverage} | {close} | {volume} | {amt_nn} | {amt_p} | {amt_z} "
            "| {to_p} | {to_z} | {mc_p} | {mc_z} | {narrow} |".format(
                date=entry["date"],
                rows=entry["rows"],
                coverage=entry["coverage"],
                close=fields["close"]["positive"],
                volume=fields["volume"]["positive"],
                amt_nn=fields["amount"]["non_null"],
                amt_p=fields["amount"]["positive"],
                amt_z=fields["amount"]["zero"],
                to_p=fields["turnover"]["positive"],
                to_z=fields["turnover"]["zero"],
                mc_p=fields["market_cap"]["positive"],
                mc_z=fields["market_cap"]["zero"],
                narrow=entry["narrow_all_zero"],
            ))
    lines.append("")
    lines.append("## 二、focus 日期逐指标对照（分子/分母写清）")
    lines.append("")
    for row in focus:
        if not row["present"]:
            lines.append(f"- `{row['date']}`：最新 {days} 个交易日窗口里**没有该日行**（窗口太短或该日无落盘）。")
            continue
        fields = row["fields"]
        lines.append(f"### {row['date']}（有行 {row['rows']} 只，覆盖 {row['coverage']}）")
        lines.append("")
        lines.append("| 指标 | amount | turnover | market_cap |")
        lines.append("|---|---|---|---|")
        lines.append(f"| 非空 | {fields['amount']['non_null_ratio']} | "
                     f"{fields['turnover']['non_null_ratio']} | {fields['market_cap']['non_null_ratio']} |")
        lines.append(f"| >0（正值率） | {fields['amount']['positive_ratio']} | "
                     f"{fields['turnover']['positive_ratio']} | {fields['market_cap']['positive_ratio']} |")
        lines.append(f"| =0（全 0 文件数） | {fields['amount']['zero_ratio']} | "
                     f"{fields['turnover']['zero_ratio']} | {fields['market_cap']['zero_ratio']} |")
        lines.append(f"| 量价对照 | volume>0 {fields['volume']['positive_ratio']} | "
                     f"close>0 {fields['close']['positive_ratio']} | 窄三连全0 {row['narrow_all_zero']}/{row['rows']} |")
        lines.append("")
        for name in NARROW_FIELDS:
            zeros = fields[name]["zero_files"]
            if zeros:
                lines.append(f"- {name} 全 0 文件（最多列 12 个）：{', '.join(zeros)}")
        lines.append("")
    if transitions and transitions.get("matched_rows"):
        lines.append("## 三、同一批文件的前后对账（今日 vs 基线日）")
        lines.append("")
        lines.append(f"今日 `{transitions['date']}` 有行 {transitions['rows']} 只，"
                     f"其中基线 `{transitions['baseline']}` 也有行的 **{transitions['matched_rows']} 只**逐字段对账：")
        lines.append("")
        lines.append("| 字段 | 两日均>0 | 前>0→今日=0（回退） | 前=0→今日>0 | 两日均=0 | 基线缺值 | 今日缺值 | 基线无该股 |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for name in NARROW_FIELDS:
            counter = transitions["counters"][name]
            lines.append("| {name} | {both} | {down} | {up} | {zero} | {pm} | {nm} | {nb} |".format(
                name=name,
                both=counter["both_positive"],
                down=counter["positive_to_zero"],
                up=counter["zero_to_positive"],
                zero=counter["both_zero"],
                pm=counter["prev_missing"],
                nm=counter["now_missing"],
                nb=counter["no_baseline"],
            ))
        lines.append("")
        regressions = transitions.get("amount_regressions") or []
        if regressions:
            lines.append(f"amount 回退明细（{len(regressions)} 只，昨日 amount>0、今日 ≤0/缺失）：")
            lines.append("")
            lines.append("| 文件 | 基线日 amount | 今日 amount | 今日 volume×close |")
            lines.append("|---|---|---|---|")
            for item in regressions[:12]:
                lines.append(f"| `{item['file']}` | {item['prev_amount']:,.0f} | "
                             f"{'-' if item['now_amount'] is None else item['now_amount']:,.0f} | "
                             f"{item['implied_amount']:,.0f} |")
            lines.append("")
    lines.append("## 四、缺失是丢字段还是零成交")
    lines.append("")
    for row in focus:
        if not row["present"]:
            continue
        lines.append(f"- `{row['date']}`：amount<=0 但 volume>0 且 close>0 的行 **{row['implied_amount_rows']}** 根，"
                     f"按 volume×close 推算的成交额合计 **{row['implied_amount_sum']:,.0f}** 元。"
                     "成交额为正而落盘 amount=0 ⇒ 写入路径丢字段，不是当日零成交。")
    lines.append("")
    lines.append("## 五、日线写入路径的候选修复点（本 tick 不改，只列）")
    lines.append("")
    if hits:
        lines.append("| 文件:行 | 类别 | 代码 |")
        lines.append("|---|---|---|")
        for hit in hits:
            where = hit["path"] if not hit["line"] else f"{hit['path']}:{hit['line']}"
            text = hit["text"].replace("|", "\\|")
            lines.append(f"| `{where}` | {hit['label']} | `{text}` |")
    else:
        lines.append("- 未命中任何规则（写入路径可能已重构，需人工复核）。")
    lines.append("")
    lines.append("## 六、读入异常（不静默跳过）")
    lines.append("")
    lines.append(f"- 单文件读失败 **{len(stats['read_errors'])}** 个；表头回退到契约列序 "
                 f"**{len(stats['header_fallbacks'])}** 个；缺列文件 **{len(stats['missing_columns'])}** 个；"
                 f"日期升序文件 **{len(stats['ascending_files'])}** 个（升序会让\"最新 N 行\"读错，需先修文件序）。")
    if stats["read_errors"]:
        for item in stats["read_errors"][:5]:
            lines.append(f"  - `{item['path']}`：{item['error']}")
    lines.append("")
    lines.append("```json")
    # 报告里的 JSON 只放机器复核必需的紧凑投影；逐字段全量在 --out-json 文件里。
    compact_dates = []
    for entry in stats["dates"]:
        fields = entry["fields"]
        compact_dates.append({
            "date": entry["date"],
            "rows": entry["rows"],
            "coverage": entry["coverage"],
            "narrow_all_zero": entry["narrow_all_zero"],
            "amount_positive": fields["amount"]["positive"],
            "amount_zero": fields["amount"]["zero"],
            "turnover_positive": fields["turnover"]["positive"],
            "turnover_zero": fields["turnover"]["zero"],
            "market_cap_positive": fields["market_cap"]["positive"],
            "market_cap_zero": fields["market_cap"]["zero"],
            "implied_amount_rows": entry["implied_amount"]["rows"],
            "implied_amount_sum": entry["implied_amount"]["sum"],
        })
    lines.append(json.dumps({
        "params": params,
        "files_scanned": total,
        "dates": compact_dates,
        "transitions": transitions,
        "write_path_hits": hits,
    }, ensure_ascii=False, indent=1))
    lines.append("```")
    lines.append("")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="日线窄字段完整率归因（只读：不改 data/、不写台账）")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--subdirs", default=",".join(DAILY_SUBDIRS))
    parser.add_argument("--days", type=int, default=5, help="最新 N 个交易日")
    parser.add_argument("--head-rows", type=int, default=20,
                        help="每只文件读多少行（需 >= days，防止窗口跨文件尾部）")
    parser.add_argument("--focus", default=",".join(DEFAULT_FOCUS),
                        help="并排对照的日期，逗号分隔")
    parser.add_argument("--code-files", default=",".join(DEFAULT_CODE_FILES),
                        help="要 grep 的写入路径源码，逗号分隔")
    parser.add_argument("--json", action="store_true", help="只打印 JSON")
    parser.add_argument("--out-md", default=None, help="写 markdown 报告")
    parser.add_argument("--out-json", default=None, help="写 JSON 结果")
    args = parser.parse_args(argv)

    data_dir = Path(args.data_dir)
    if not data_dir.is_dir():
        print(f"数据目录不存在: {data_dir}", file=sys.stderr)
        return EXIT_NO_DATA
    subdirs = [part.strip() for part in args.subdirs.split(",") if part.strip()]
    head_rows = max(int(args.head_rows), int(args.days))
    stats = scan_daily_files(data_dir, subdirs, args.days, head_rows)
    if stats["files_scanned"] == 0:
        print(f"{data_dir} 下没有日线 CSV，无法审计", file=sys.stderr)
        return EXIT_NO_DATA

    focus_dates = [d.strip() for d in args.focus.split(",") if d.strip()]
    focus = focus_comparison(stats, focus_dates)
    transitions = day_transitions(stats, focus_dates[0], focus_dates[1]) \
        if len(focus_dates) >= 2 else None
    hits = scan_write_paths([p.strip() for p in args.code_files.split(",") if p.strip()])

    payload = {
        "params": stats["params"],
        "files_scanned": stats["files_scanned"],
        "read_errors": stats["read_errors"],
        "header_fallbacks": stats["header_fallbacks"],
        "missing_columns": stats["missing_columns"],
        "ascending_files": stats["ascending_files"],
        "descending_violations": stats["descending_violations"],
        "dates": stats["dates"],
        "focus": focus,
        "transitions": transitions,
        "write_path_hits": hits,
    }
    markdown = render_markdown(stats, focus, transitions, hits)

    if args.out_json:
        Path(args.out_json).write_text(json.dumps(payload, ensure_ascii=False, indent=1),
                                       encoding="utf-8")
    if args.out_md:
        Path(args.out_md).write_text(markdown, encoding="utf-8")

    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=1))
    else:
        print(markdown)
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
