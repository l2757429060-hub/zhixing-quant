#!/usr/bin/env python3
"""scripts/daily_csv_schema_census.py — 全池日线 CSV 结构普查（q-701，只读）

要回答的问题：**data/{00,30,60,68} 下 5192 个日线 CSV，结构上到底有多少种坏法。**
此前所有"缺字段/停更"的归因都默认这些文件是同一张表；一旦有文件表头不同、
编码不同、行短一截，下游按列位取数就会静默错位。本脚本一次盘清：

1. 表头一致性：与契约 `date,open,high,low,close,volume,amount,turnover,market_cap`
   逐字节比对，列出不一致的表头（含列数）；
2. 列数异常：数据行短行（< 表头列数）/ 宽行（> 表头列数），计数 + 前 10 清单；
3. 编码：UTF-8 BOM、UTF-8 解码失败（回退 gb18030 成功/仍失败），计数 + 前 10；
4. 空行 / 空文件：纯空行计数、0 数据行文件清单；
5. 日期格式：非 `YYYY-MM-DD` 或日历上不存在的日期，重复日期，排序（倒序/升序/混合）；
6. 行数分布：min / median / max / mean，以及 0 行、<100 行等分桶。

只读：只打开 CSV 读，不写 `data/`、不写台账、不联网。退出码：

    0  普查正常完成（坏文件正是要报的，不算失败）
    2  数据目录不存在 / 一个日线 CSV 都没扫到

用法::

    python scripts/daily_csv_schema_census.py
    python scripts/daily_csv_schema_census.py --json
    python scripts/daily_csv_schema_census.py --out-md reports/x.md --out-json reports/x.json
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import statistics
import sys
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

DAILY_SUBDIRS: tuple[str, ...] = ("00", "30", "60", "68")
EXPECTED_HEADER: tuple[str, ...] = (
    "date", "open", "high", "low", "close", "volume", "amount", "turnover", "market_cap",
)
EXPECTED_HEADER_TEXT = ",".join(EXPECTED_HEADER)
BOM = b"\xef\xbb\xbf"
TOP_N = 10
EXIT_OK = 0
EXIT_NO_DATA = 2


@dataclass
class FileCensus:
    """单个 CSV 的结构体检结果。"""

    path: str
    bytes: int = 0
    header_text: str = ""
    header_ok: bool = False
    header_cols: int = 0
    bom: bool = False
    encoding: str = "utf-8"
    rows: int = 0
    blank_lines: int = 0
    short_rows: int = 0
    wide_rows: int = 0
    bad_dates: int = 0
    duplicate_dates: int = 0
    date_order: str = "empty"  # desc / asc / mixed / single / empty
    first_date: str = ""
    last_date: str = ""
    samples: dict[str, list[str]] = field(default_factory=dict)


def _iter_paths(data_dir: Path) -> Iterable[Path]:
    for sub in DAILY_SUBDIRS:
        root = data_dir / sub
        if not root.is_dir():
            continue
        yield from sorted(root.glob("*.csv"))


def _decode(raw: bytes) -> tuple[str, str, bool]:
    """返回 (文本, 编码标签, 是否 BOM)。UTF-8 失败回退 gb18030，再失败 latin-1。"""
    bom = raw.startswith(BOM)
    body = raw[len(BOM):] if bom else raw
    try:
        return body.decode("utf-8"), ("utf-8-bom" if bom else "utf-8"), bom
    except UnicodeDecodeError:
        try:
            return body.decode("gb18030"), "gb18030", bom
        except UnicodeDecodeError:
            return body.decode("latin-1", errors="replace"), "latin-1-lossy", bom


def _valid_date(token: str) -> bool:
    if len(token) != 10 or token[4] != "-" or token[7] != "-":
        return False
    try:
        dt.date.fromisoformat(token)
    except ValueError:
        return False
    return True


def scan_file(path: Path, data_dir: Path) -> FileCensus:
    """只读扫描单个 CSV，返回结构体检结果。"""
    rel = path.relative_to(data_dir).as_posix()
    census = FileCensus(path=rel)
    raw = path.read_bytes()
    census.bytes = len(raw)
    text, encoding, bom = _decode(raw)
    census.encoding = encoding
    census.bom = bom

    # splitlines 处理 \r\n/\n；末尾换行不产生数据行。
    lines = text.splitlines()
    if lines and lines[-1] == "":
        lines = lines[:-1]
    if not lines:
        census.date_order = "empty"
        return census

    census.header_text = lines[0].strip().lstrip("\ufeff")
    census.header_cols = len(census.header_text.split(",")) if census.header_text else 0
    census.header_ok = census.header_text == EXPECTED_HEADER_TEXT
    samples: dict[str, list[str]] = {}

    def add(kind: str, line: str, idx: int) -> None:
        bucket = samples.setdefault(kind, [])
        if len(bucket) < TOP_N:
            bucket.append(f"L{idx}: {line[:160]}")

    dates: list[dt.date] = []
    seen: set[str] = set()
    for idx, line in enumerate(lines[1:], start=2):
        stripped = line.strip()
        if not stripped:
            census.blank_lines += 1
            add("blank", "<empty>", idx)
            continue
        cols = stripped.split(",")
        census.rows += 1
        if len(cols) < census.header_cols:
            census.short_rows += 1
            add("short", stripped, idx)
        elif len(cols) > census.header_cols:
            census.wide_rows += 1
            add("wide", stripped, idx)
        token = cols[0].strip()
        if not _valid_date(token):
            census.bad_dates += 1
            add("bad_date", stripped, idx)
            continue
        parsed = dt.date.fromisoformat(token)
        if token in seen:
            census.duplicate_dates += 1
            add("dup_date", stripped, idx)
        seen.add(token)
        if not census.first_date:
            census.first_date = token
        census.last_date = token
        dates.append(parsed)

    if len(dates) >= 2:
        desc = all(a >= b for a, b in zip(dates, dates[1:]))
        asc = all(a <= b for a, b in zip(dates, dates[1:]))
        census.date_order = "desc" if desc else "asc" if asc else "mixed"
    elif len(dates) == 1:
        census.date_order = "single"
    else:
        census.date_order = "empty"
    census.samples = samples
    return census


def _top(counter: Counter[str]) -> list[dict[str, Any]]:
    return [{"value": k, "count": v} for k, v in counter.most_common(TOP_N)]


def _bucket(rows: int) -> str:
    if rows == 0:
        return "0"
    if rows < 100:
        return "1-99"
    if rows < 500:
        return "100-499"
    return ">=500"


def summarize(censuses: list[FileCensus]) -> dict[str, Any]:
    """把逐文件结果汇总成一份可序列化的报告体。"""
    total = len(censuses)
    rows = [c.rows for c in censuses]
    headers = Counter(c.header_text for c in censuses if not c.header_ok)
    encodings = Counter(c.encoding for c in censuses)
    orders = Counter(c.date_order for c in censuses)
    buckets = Counter(_bucket(c.rows) for c in censuses)

    def ranked(key: str) -> list[dict[str, Any]]:
        items = sorted(
            (c for c in censuses if getattr(c, key) or c.samples.get(key)),
            key=lambda c: (-getattr(c, key), c.path),
        )
        return [
            {"path": c.path, "count": getattr(c, key), "samples": c.samples.get(key, [])}
            for c in items[:TOP_N]
            if getattr(c, key) or c.samples.get(key)
        ]

    return {
        "files": total,
        "bytes": sum(c.bytes for c in censuses),
        "header_ok": sum(1 for c in censuses if c.header_ok),
        "header_bad": total - sum(1 for c in censuses if c.header_ok),
        "header_variants": _top(headers),
        "header_cols": dict(Counter(c.header_cols for c in censuses).most_common()),
        "encoding": dict(encodings.most_common()),
        "bom_files": [c.path for c in censuses if c.bom][:TOP_N],
        "files_with_short_rows": sum(1 for c in censuses if c.short_rows),
        "files_with_wide_rows": sum(1 for c in censuses if c.wide_rows),
        "short_rows_total": sum(c.short_rows for c in censuses),
        "wide_rows_total": sum(c.wide_rows for c in censuses),
        "blank_lines_total": sum(c.blank_lines for c in censuses),
        "files_with_blank_lines": sum(1 for c in censuses if c.blank_lines),
        "bad_date_files": sum(1 for c in censuses if c.bad_dates),
        "bad_dates_total": sum(c.bad_dates for c in censuses),
        "dup_date_files": sum(1 for c in censuses if c.duplicate_dates),
        "dup_dates_total": sum(c.duplicate_dates for c in censuses),
        "date_order": dict(orders.most_common()),
        "rows": {
            "min": min(rows) if rows else 0,
            "median": statistics.median(rows) if rows else 0,
            "max": max(rows) if rows else 0,
            "mean": round(statistics.mean(rows), 1) if rows else 0,
            "total": sum(rows),
        },
        "row_buckets": dict(buckets.most_common()),
        "empty_files": [c.path for c in censuses if c.rows == 0][:TOP_N],
        "shortest_files": [
            {"path": c.path, "rows": c.rows, "first": c.first_date, "last": c.last_date}
            for c in sorted(censuses, key=lambda c: (c.rows, c.path))[:TOP_N]
        ],
        "date_range": {
            "newest": max((c.first_date for c in censuses if c.first_date), default=""),
            "oldest": min((c.last_date for c in censuses if c.last_date), default=""),
        },
        "top": {
            "short_rows": ranked("short_rows"),
            "wide_rows": ranked("wide_rows"),
            "blank_lines": ranked("blank_lines"),
            "bad_dates": ranked("bad_dates"),
            "dup_dates": ranked("duplicate_dates"),
            "header_bad": [
                {"path": c.path, "header": c.header_text, "cols": c.header_cols}
                for c in censuses if not c.header_ok
            ][:TOP_N],
        },
    }


def render_markdown(summary: dict[str, Any], title: str) -> str:
    def fmt_top(items: list[dict[str, Any]], show_samples: bool = True) -> list[str]:
        if not items:
            return ["- 无"]
        out = []
        for item in items:
            parts = [f"- `{item['path']}`｜{item.get('count', '')}"]
            if show_samples:
                samples = item.get("samples") or []
                if samples:
                    parts.append(f"  - `{samples[0]}`")
            out.append("\n".join(parts))
        return out

    r = summary["rows"]
    header_bad = [
        f"- `{h['path']}`｜{h['cols']} 列｜`{h['header'][:120]}`"
        for h in summary["top"]["header_bad"]
    ] or ["- 无"]
    lines = [
        f"# {title}",
        "",
        f"- 扫描文件：**{summary['files']}** 个，合计 {summary['bytes'] / 1024 / 1024:.1f} MB（只读）",
        f"- 表头：契约一致 {summary['header_ok']}｜不一致 {summary['header_bad']}",
        f"- 编码分布：`{json.dumps(summary['encoding'], ensure_ascii=False)}`｜BOM {len(summary['bom_files'])} 个（前 10）",
        f"- 数据行合计：{r['total']}｜min {r['min']} / median {r['median']} / max {r['max']} / mean {r['mean']}",
        f"- 行数分桶：`{json.dumps(summary['row_buckets'], ensure_ascii=False)}`",
        f"- 空/坏行：空行 {summary['blank_lines_total']}（{summary['files_with_blank_lines']} 文件）｜"
        f"短行 {summary['short_rows_total']}（{summary['files_with_short_rows']} 文件）｜"
        f"宽行 {summary['wide_rows_total']}（{summary['files_with_wide_rows']} 文件）",
        f"- 日期：格式异常 {summary['bad_dates_total']}（{summary['bad_date_files']} 文件）｜"
        f"重复日期 {summary['dup_dates_total']}（{summary['dup_date_files']} 文件）｜"
        f"排序 `{json.dumps(summary['date_order'], ensure_ascii=False)}`",
        f"- 日期范围：{summary['date_range']['oldest']} → {summary['date_range']['newest']}",
        "",
        "## 口径",
        "",
        "- 数据行 = 非空数据行（坏列型、坏日期也算行，分别单独计数）；表头行不计。",
        "- 日期合法 = `YYYY-MM-DD` 且日历上存在；`first/last` 指文件首行/末行的日期（现存数据倒序，首行最新）。",
        "- 短行/宽行按「相对表头列数」判，不用固定 9 掩盖表头本身错。",
        "- 非 UTF-8 先回退 gb18030，仍失败记 latin-1-lossy；BOM 单独计数。",
        "- 排序按相邻日期比较：全部不升=desc，全部不降=asc，其余=mixed。",
        "",
        "## 异常清单（前 10）",
        "",
        "### 表头不一致",
        *header_bad,
        "",
        "### 短行",
        *fmt_top(summary["top"]["short_rows"]),
        "",
        "### 宽行",
        *fmt_top(summary["top"]["wide_rows"]),
        "",
        "### 空行",
        *fmt_top(summary["top"]["blank_lines"]),
        "",
        "### 日期格式异常",
        *fmt_top(summary["top"]["bad_dates"]),
        "",
        "### 重复日期",
        *fmt_top(summary["top"]["dup_dates"]),
        "",
        "### 历史最短 10 个文件（行数口径）",
        *([
            f"- `{s['path']}`｜{s['rows']} 行｜首行 {s['first']} → 末行 {s['last']}（新→旧）"
            for s in summary.get("shortest_files", [])
        ] or ["- 无"]),
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="全池日线 CSV 结构普查（只读）")
    parser.add_argument("--data-dir", default="data", help="日线根目录（默认 data/）")
    parser.add_argument("--json", action="store_true", help="stdout 输出 JSON")
    parser.add_argument("--out-md", help="写入 Markdown 报告路径")
    parser.add_argument("--out-json", help="写入 JSON 结果路径")
    parser.add_argument("--limit", type=int, help="只扫前 N 个文件（调试用）")
    args = parser.parse_args(argv)

    data_dir = Path(args.data_dir)
    if not data_dir.is_dir():
        print(f"数据目录不存在：{data_dir}", file=sys.stderr)
        return EXIT_NO_DATA
    paths = list(_iter_paths(data_dir))
    if args.limit:
        paths = paths[: args.limit]
    if not paths:
        print(f"未扫到任何日线 CSV：{data_dir}/{{{','.join(DAILY_SUBDIRS)}}}", file=sys.stderr)
        return EXIT_NO_DATA

    censuses = [scan_file(p, data_dir) for p in paths]
    summary = summarize(censuses)
    title = f"全池日线 CSV 结构普查（{summary['files']} 文件）"

    md = render_markdown(summary, title)
    if args.out_md:
        Path(args.out_md).write_text(md + "\n", encoding="utf-8")
    if args.out_json:
        Path(args.out_json).write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    else:
        print(md)
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
