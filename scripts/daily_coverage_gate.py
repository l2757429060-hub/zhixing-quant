#!/usr/bin/env python
"""scripts/daily_coverage_gate.py — 独立日线覆盖率门禁（只读，q-694 / b-555 准备件）

一条命令回答：**目标交易日的日线覆盖够不够？缺哪些？有没有坏样本混进来？**

    python scripts/daily_coverage_gate.py --date 2026-12-07
    python scripts/daily_coverage_gate.py --date 2026-12-04 --json
    python scripts/daily_coverage_gate.py                  # 默认=最近已收盘交易日（上海时钟）

口径（写死在这里，下游 b-555 的 forward_preflight ① 直接复用即可）：

* ``total``      = 枚举到的 ``data/<两位前缀>/<代码>.csv`` 文件数（硬分母，含不可解析文件）
* ``parseable``  = 表头合法、至少能读出一行数据的文件数
* ``with_bar``   = 存在**目标交易日且通过校验**的 bar 的文件数（当日 bar 占比的分子）
* ``ratio``      = ``with_bar / total``（门禁口径；不可解析文件计入分母，宁严勿松）
* ``ratio_of_parseable`` = ``with_bar / parseable``（只做参考，不参与判定）
* 判定：``ratio >= 0.90`` → PASS(rc=0)，否则 FAIL(rc=1)；数据目录为空/日期非法/非交易日 → rc=2

坏样本（当日 bar 存在但不可用，一律**不计入 with_bar**，并单独列出）：

* 价格列非有限数 / <=0；``high < low``；``open``/``close`` 越出 ``[low, high]``
* ``volume`` 非有限数或为负；可选列（amount/turnover/market_cap）非数字
* 同一文件内目标日重复行：OHLC 不一致 = ``duplicate_conflict``，完全一致 = ``duplicate_row``
  （只查目标日相邻行；全历史重复交给 ``utils.daily_bar_audit``，本器不越界）

降级（不判 FAIL，只提示）：当日 bar 价格/量为真但 ``amount``/``turnover``/``market_cap`` <= 0
——2026-12-07 那 23 根当日 bar 全是这种（amount=0），源端只补了价量。

分目录枚举：默认只认两位数字前缀目录（00/30/60/68…），``data/logs``、``data/archive``
等不会被误算进分母。日线按日期**倒序**存放，本器只读文件头 ``--scan-lines`` 行（默认 60），
遇到乱序文件自动继续扫到目标日。

退出码：0 PASS｜1 FAIL（覆盖率不足）｜2 输入/数据错误（含非交易日、空目录）
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from collections import Counter
from datetime import date, datetime
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = ROOT / "data"
DEFAULT_THRESHOLD = 0.90
DEFAULT_SCAN_LINES = 60
DEFAULT_MISSING = 20

PREFIX_RE = re.compile(r"^\d{2}$")
REQUIRED_COLUMNS = ("date", "open", "high", "low", "close", "volume")
OPTIONAL_COLUMNS = ("amount", "turnover", "market_cap")

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# 脚本模式（python scripts/xxx.py）下 sys.path[0] 是 scripts/，把仓库根插到最前，
# 既找得到 utils.trading_calendar，也不遮蔽任何标准库。
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:  # 交易日历是唯一日期口径来源；缺日历包时退化为「工作日」判定
    from utils.trading_calendar import (  # noqa: F401
        SHANGHAI,
        is_trading_day,
        latest_completed_trading_day,
        shanghai_now,
    )
except Exception:  # noqa: BLE001
    SHANGHAI = None
    shanghai_now = None
    is_trading_day = None
    latest_completed_trading_day = None


# --------------------------------------------------------------------------- 日期

def parse_date(value: str | None) -> date | None:
    """YYYY-MM-DD（也容忍 ISO 时间戳，带时区的先转上海再取日期）。非法返回 None。"""
    if value is None:
        return None
    try:
        dt = datetime.fromisoformat(str(value))
    except (TypeError, ValueError):
        return None
    if dt.tzinfo is not None and SHANGHAI is not None:
        dt = dt.astimezone(SHANGHAI)
    return dt.date()


def default_target_date() -> date:
    """默认目标日 = 最近**已收盘**交易日（上海 16:00 为界），不是「今天」。

    零点后跑本器时，latest_completed_trading_day 仍回上一交易日，
    不会拿当天还没收盘的日期去算 0% 覆盖率。
    """
    if shanghai_now is not None and latest_completed_trading_day is not None:
        return latest_completed_trading_day(as_of=shanghai_now())
    today = date.today()
    return today


def trading_day_ok(day: date) -> bool:
    if is_trading_day is None:
        return day.weekday() < 5
    return bool(is_trading_day(day))


# --------------------------------------------------------------------------- 枚举

def iter_csv_files(data_dir: Path, prefixes: Iterable[str] | None = None) -> list[Path]:
    """data/<两位数字前缀>/<代码>.csv，按路径排序。tests 里可用 <tmp>/00/000001.csv。"""
    root = Path(data_dir)
    if not root.is_dir():
        return []
    allowed = {str(p) for p in prefixes} if prefixes else None
    files: list[Path] = []
    for sub in sorted(root.iterdir(), key=lambda p: p.name):
        if not sub.is_dir() or not PREFIX_RE.match(sub.name):
            continue
        if allowed is not None and sub.name not in allowed:
            continue
        for path in sorted(sub.glob("*.csv"), key=lambda p: p.name):
            if path.is_file():
                files.append(path)
    return files


# --------------------------------------------------------------------------- 单文件

def _number(text: str) -> float:
    value = float(str(text).strip())
    if not math.isfinite(value):
        raise ValueError("not_finite")
    return value


def validate_bar(row: list[str], columns: dict[str, int]) -> tuple[bool, str, list[str]]:
    """校验一行日线。返回 (是否可用, 坏样本原因, 降级原因列表)。"""
    need = max(columns[name] for name in REQUIRED_COLUMNS)
    if len(row) < need + 1:
        return False, f"short_row(need>={need + 1},got={len(row)})", []
    try:
        open_ = _number(row[columns["open"]])
        high = _number(row[columns["high"]])
        low = _number(row[columns["low"]])
        close = _number(row[columns["close"]])
        volume = _number(row[columns["volume"]])
    except (TypeError, ValueError):
        return False, "price_not_finite", []
    if min(open_, high, low, close) <= 0:
        return False, "price_non_positive", []
    if high < low:
        return False, "high_lt_low", []
    tol = 1e-9 * max(1.0, abs(high))
    if open_ < low - tol or open_ > high + tol or close < low - tol or close > high + tol:
        return False, "ohlc_out_of_range", []
    if volume < 0:
        return False, "negative_volume", []
    degraded: list[str] = []
    for name in OPTIONAL_COLUMNS:
        index = columns.get(name)
        if index is None or index >= len(row):
            continue
        text = str(row[index]).strip()
        if not text:
            continue
        try:
            value = _number(text)
        except (TypeError, ValueError):
            return False, f"non_numeric:{name}", []
        if value <= 0:
            degraded.append(f"{name}<=0")
    return True, "", degraded


def scan_file(path: Path, target: date, scan_lines: int = DEFAULT_SCAN_LINES) -> dict[str, Any]:
    """扫单只股票 CSV 是否含目标日 bar。status ∈ with_bar/missing/bad/unreadable。"""
    target_str = target.isoformat()
    result: dict[str, Any] = {
        "code": path.stem,
        "status": "missing",
        "latest": None,
        "reason": "",
        "degraded": [],
    }
    try:
        handle = open(path, "r", encoding="utf-8-sig", newline="")
    except OSError as exc:
        result.update(status="unreadable", reason=f"open_error:{type(exc).__name__}")
        return result
    with handle:
        reader = csv.reader(handle)
        try:
            header = [str(c).strip().lower() for c in next(reader)]
        except StopIteration:
            result.update(status="unreadable", reason="empty_file")
            return result
        columns = {name: index for index, name in enumerate(header)}
        absent = [name for name in REQUIRED_COLUMNS if name not in columns]
        if absent:
            result.update(status="unreadable", reason="header_missing:" + ",".join(absent))
            return result

        matched: list[list[str]] = []
        rows_seen = 0
        prev_iso: str | None = None
        descending = True
        order_known = False
        exhausted = False
        for row in reader:
            if not row or not str(row[0]).strip():
                continue
            rows_seen += 1
            iso = str(row[0]).strip()[:10]
            if result["latest"] is None:
                result["latest"] = iso
            if prev_iso is not None and not order_known:
                # 用前两行定序：正常文件是倒序（最新在前）；乱序/升序文件退回窗口内顺序扫
                descending = iso < prev_iso
                order_known = True
            prev_iso = iso
            if iso == target_str:
                matched.append(row)
                continue
            if order_known and descending and iso < target_str:
                break  # 倒序且已越过目标日：不会再有当日 bar
            if rows_seen >= scan_lines:
                exhausted = True
                break

        if not matched:
            result["reason"] = (
                f"scan_window_exhausted({scan_lines})" if exhausted else "no_bar_for_date"
            )
            return result

        if len(matched) > 1:
            first = matched[0]
            same = all(
                [str(cell).strip() for cell in item] == [str(cell).strip() for cell in first]
                for item in matched[1:]
            )
            result.update(
                status="bad",
                reason="duplicate_row" if same else "duplicate_conflict",
            )
            return result

        ok, reason, degraded = validate_bar(matched[0], columns)
        if not ok:
            result.update(status="bad", reason=reason)
            return result
        result.update(status="with_bar", reason="ok", degraded=degraded)
        return result


# --------------------------------------------------------------------------- 汇总

def coverage_report(
    data_dir: Path | str = DEFAULT_DATA_DIR,
    target: date | None = None,
    *,
    prefixes: Iterable[str] | None = None,
    scan_lines: int = DEFAULT_SCAN_LINES,
    threshold: float = DEFAULT_THRESHOLD,
    allow_nontrading: bool = False,
) -> dict[str, Any]:
    """全池覆盖率报告。b-555/forward_preflight 可直接 import 本函数复用。"""
    day = target or default_target_date()
    report: dict[str, Any] = {
        "date": day.isoformat(),
        "threshold": threshold,
        "total": 0,
        "parseable": 0,
        "with_bar": 0,
        "ratio": 0.0,
        "ratio_of_parseable": 0.0,
        "verdict": "ERROR",
        "error": "",
        "missing_count": 0,
        "missing": [],
        "bad": [],
        "unreadable": [],
        "degraded": [],
        "latest_counts": {},
        "data_dir": str(Path(data_dir)),
    }
    if not trading_day_ok(day) and not allow_nontrading:
        report["error"] = f"nontrading_date:{day.isoformat()}"
        return report

    files = iter_csv_files(Path(data_dir), prefixes)
    report["total"] = len(files)
    if not files:
        report["error"] = "no_csv_files"
        return report

    results = [scan_file(path, day, scan_lines) for path in files]
    parseable = sum(1 for item in results if item["status"] != "unreadable")
    with_bar = sum(1 for item in results if item["status"] == "with_bar")
    ratio = with_bar / len(files)
    report.update(
        parseable=parseable,
        with_bar=with_bar,
        ratio=round(ratio, 6),
        ratio_of_parseable=round(with_bar / parseable, 6) if parseable else 0.0,
    )

    report["bad"] = [
        {"code": item["code"], "reason": item["reason"], "latest": item["latest"]}
        for item in results
        if item["status"] == "bad"
    ]
    report["unreadable"] = [
        {"code": item["code"], "reason": item["reason"], "latest": item["latest"]}
        for item in results
        if item["status"] == "unreadable"
    ]
    report["degraded"] = [
        {"code": item["code"], "flags": item["degraded"]}
        for item in results
        if item["status"] == "with_bar" and item["degraded"]
    ]
    # 缺失清单：先按「最新 bar 日期」从旧到新（最陈的先看），同日期按代码
    missing = [item for item in results if item["status"] != "with_bar"]
    missing.sort(key=lambda item: (item["latest"] or "", item["code"]))
    report["missing_count"] = len(missing)
    report["missing"] = [
        {
            "code": item["code"],
            "latest": item["latest"],
            "reason": item["reason"],
            "status": item["status"],
        }
        for item in missing
    ]
    latest_counter = Counter(item["latest"] or "?" for item in results)
    report["latest_counts"] = dict(latest_counter.most_common(5))

    report["verdict"] = "PASS" if ratio >= threshold else "FAIL"
    return report


def render_report(report: dict[str, Any], *, missing: int = DEFAULT_MISSING) -> str:
    head = (
        f"日期 {report['date']}｜total={report['total']} "
        f"parseable={report['parseable']} with_bar={report['with_bar']} "
        f"ratio={report['ratio'] * 100:.2f}% (门禁 {report['threshold'] * 100:.1f}%) "
        f"→ {report['verdict']}"
    )
    lines = [head]
    if report["error"]:
        lines.append(f"ERROR {report['error']}")
        return "\n".join(lines)
    latest = "、".join(f"{day}×{count}" for day, count in report["latest_counts"].items())
    lines.append(
        f"分母口径：with_bar/total（不可解析 {len(report['unreadable'])} 个计入分母）；"
        f"with_bar/parseable={report['ratio_of_parseable'] * 100:.2f}%"
    )
    lines.append(f"最新 bar 日期：{latest}")
    lines.append(
        f"坏样本 {len(report['bad'])}｜不可解析 {len(report['unreadable'])}｜"
        f"降级 {len(report['degraded'])}"
    )
    for item in report["bad"][:5]:
        lines.append(f"  BAD {item['code']} latest={item['latest']} {item['reason']}")
    for item in report["unreadable"][:5]:
        lines.append(f"  UNREADABLE {item['code']} {item['reason']}")
    if report["degraded"]:
        sample = "、".join(
            f"{item['code']}({','.join(item['flags'])})" for item in report["degraded"][:5]
        )
        lines.append(f"  降级样本：{sample}")
    if report["missing_count"]:
        lines.append(f"缺失前 {missing}（共 {report['missing_count']}）：")
        for item in report["missing"][:missing]:
            lines.append(
                f"  {item['code']}  latest={item['latest'] or '?'}  {item['status']}/{item['reason']}"
            )
    return "\n".join(lines)


# --------------------------------------------------------------------------- CLI

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="独立日线覆盖率门禁（只读）")
    parser.add_argument("--date", default=None, help="目标交易日 YYYY-MM-DD（默认最近已收盘交易日）")
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR), help="data 目录根")
    parser.add_argument("--prefixes", default="", help="逗号分隔的前缀目录，如 00,30（默认全部两位数字目录）")
    parser.add_argument("--scan-lines", type=int, default=DEFAULT_SCAN_LINES, help="每文件最多读多少行")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD, help="覆盖率门禁，默认 0.90")
    parser.add_argument("--missing", type=int, default=DEFAULT_MISSING, help="缺失清单打印条数，默认 20")
    parser.add_argument("--json", action="store_true", help="输出 JSON")
    parser.add_argument("--allow-nontrading", action="store_true", help="允许对非交易日跑（正常应 rc=2）")
    args = parser.parse_args(argv)

    if args.scan_lines <= 0:
        print("ERROR bad_scan_lines: 必须 > 0")
        return 2
    if not (0 < args.threshold <= 1):
        print("ERROR bad_threshold: 应在 (0, 1]")
        return 2

    target = parse_date(args.date) if args.date else default_target_date()
    if target is None:
        print(f"ERROR bad_date: {args.date!r} 不是 YYYY-MM-DD")
        return 2

    prefixes = [item.strip() for item in args.prefixes.split(",") if item.strip()] or None
    report = coverage_report(
        args.data_dir,
        target,
        prefixes=prefixes,
        scan_lines=args.scan_lines,
        threshold=args.threshold,
        allow_nontrading=args.allow_nontrading,
    )
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=1))
    else:
        print(render_report(report, missing=args.missing))

    if report["error"]:
        return 2
    return 0 if report["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
