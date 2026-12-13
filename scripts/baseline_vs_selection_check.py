#!/usr/bin/env python3
"""scripts/baseline_vs_selection_check.py — 基准价 ↔ selection.json 对账（q-623 / b-498 准备件）

为什么要有这一件：22:30 归档落盘后，首条前瞻快照的 T+0 对账要用
`data/forward/price_baseline_YYYYMMDD.json` 里的当日收盘价。基准价文件只要**漏掉**
入选票、或 `close` 记成 null/0、或 `prev_close` 不是上一交易日的收盘，对账那一步
不会报错——它照常算出一个假收益写进 A 级证据链。所以要在「落盘 → 对账」之间插一道
机械核对，把三种错在上游拦住：

| kind | 判据 | 级别 |
|---|---|---|
| PICK_NO_BASELINE | 入选票（consensus）在基准价 rows 里整行找不到 | FAIL |
| PICK_PRICE_MISSING | 入选票的 `close` 缺失/null/≤0（下游会拿它当买入基准） | FAIL |
| PICK_PREV_MISSING | 入选票的 `prev_close` 缺失（涨停价/滑点判据要用它） | WARN |
| BASELINE_DATE_MISMATCH | 基准价 `trade_date` ≠ 本轮 `--date` | FAIL |
| BASELINE_DUP_CODE | 同一 code 在基准价里出现多次（对账取到哪一行不确定） | FAIL |
| ARCHIVE_DATE_MISMATCH | 归档目录名前缀日期 ≠ `--date` | FAIL |
| SIGNAL_DATE_MISMATCH | 归档 `evaluation_metadata.signal_date` ≠ `--date` | FAIL |
| ARCHIVE_FIXTURE | 显式传入的归档带 `guards_skipped`/`synthetic`（夹具池不是全市场） | FAIL |
| PICK_DUP | 同一 code 在 consensus 里出现多次 | WARN |
| CLOSE_MISMATCH | 基准价 `close` 与本地日线当日收盘差 > 2%（0.5%~2% 记 WARN） | FAIL/WARN |
| PREV_CLOSE_MISMATCH | 基准价 `prev_close` 与本地日线上一交易日收盘差 > 2%（同上） | FAIL/WARN |
| LOCAL_BAR_MISSING | 本地 `data/<板>/<code>.csv` 不存在，口径核不了 | SKIP |
| LOCAL_DATA_STALE | 本地日线还没有 `--date` 那根 bar（15:52 预置时数据还没更新） | SKIP |

「T+0 口径」在这里的定义是**可复算**的：基准价的 `close` 必须等于本地日线
`trade_date` 那根的收盘，`prev_close` 必须等于**日期上紧邻的前一根**（不是「昨天」，
是上一交易日）。两条都对上，22:30 台账里的 T+0 基准才是同一天同一次结算价。

只读：不写 `data/forward/`、不写台账、不改任何归档。22:30 归档落盘后一条命令：

    python scripts/baseline_vs_selection_check.py
    python scripts/baseline_vs_selection_check.py --date 2026-12-07 --json
    python scripts/baseline_vs_selection_check.py --archive data/reports/selections/2026-12-07_223001_123456

退出码：

    0  无 FAIL（可以带 WARN/SKIP：缺 prev_close、缺本地 bar——都逐条列出来）
    1  至少一条 FAIL（连带首条快照会被算错，必须先修）
    2  跑不起来：基准价缺失/读不懂，或当日**生产**归档还没落盘（22:30 之前属预期）

归档选择复用 `pipeline/forward_ledger.py::scan_source_archives` 的口径（夹具
`stats.guards_skipped=True` 与 `synthetic_data` 一律不算生产来源），但不 import 它——
那一路要背 pandas，核对脚本必须能在本机任何 python 下裸跑。
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

FAIL = "FAIL"
WARN = "WARN"
SKIP = "SKIP"

#: 基准价文件名口径，与 scripts/forward_price_baseline_prep.py::output_path 同源
FILE_PREFIX = "price_baseline_"
#: 两个来源（腾讯行情 / 本地日线）同一根收盘的容差：四位小数四舍五入绰绰有余
CLOSE_WARN = 0.005
#: 超过 2% 就不是四舍五入了：要么除权未复权，要么一边拿错了日子
CLOSE_FAIL = 0.02


def trade_date_today() -> str:
    return datetime.now().astimezone().strftime("%Y-%m-%d")


def file_date(path: Path) -> str | None:
    """从 `price_baseline_YYYYMMDD.json` 取日期 → YYYY-MM-DD；不合口径返回 None。"""
    stem = Path(path).stem
    if not stem.startswith(FILE_PREFIX):
        return None
    raw = stem[len(FILE_PREFIX):]
    if len(raw) != 8 or not raw.isdigit():
        return None
    try:
        return datetime.strptime(raw, "%Y%m%d").strftime("%Y-%m-%d")
    except ValueError:
        return None


def baseline_path_for(trade_date: str, out_dir: Path) -> Path:
    return Path(out_dir) / f"{FILE_PREFIX}{trade_date.replace('-', '')}.json"


def archive_skip_reason(archive: Path) -> str:
    """归档不能当生产来源的原因；空串 = 可用。口径抄 forward_ledger._archive_skip_reason。"""
    try:
        payload = json.loads((archive / "selection.json").read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001 —— 读不出按不可用，不赌它是生产
        return f"unreadable:{type(exc).__name__}"
    if not isinstance(payload, dict):
        return "unreadable:not_dict"
    stats = payload.get("stats") or {}
    if isinstance(stats, dict) and stats.get("guards_skipped") is True:
        return "guards_skipped"
    meta = payload.get("evaluation_metadata") or {}
    if payload.get("synthetic_data") or (isinstance(meta, dict) and meta.get("synthetic") is True):
        return "synthetic"
    return ""


def scan_production_archives(selections_dir: Path, trade_date: str) -> tuple[list[Path], list[tuple[str, str]]]:
    """当日归档按目录名倒序 → (生产归档, [(被跳过的目录名, 原因)])。"""
    selections_dir = Path(selections_dir)
    if not selections_dir.is_dir():
        return [], []
    prefix = f"{trade_date}_"
    candidates = sorted(
        (p for p in selections_dir.iterdir()
         if p.is_dir() and p.name.startswith(prefix) and (p / "selection.json").exists()),
        key=lambda p: p.name, reverse=True,
    )
    production: list[Path] = []
    skipped: list[tuple[str, str]] = []
    for p in candidates:
        reason = archive_skip_reason(p)
        if reason:
            skipped.append((p.name, reason))
        else:
            production.append(p)
    return production, skipped


def load_json(path: Path) -> dict:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{Path(path).name} 顶层不是对象")
    return payload


def _finite_positive(value: Any) -> float | None:
    """有限正数才算价格；bool 是 int 的子类要排掉，0/负/null 一律按缺失。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    val = float(value)
    if not math.isfinite(val) or val <= 0:
        return None
    return val


def _rel_diff(a: float, b: float) -> float:
    return abs(a / b - 1.0) if b else math.inf


def _price_severity(price: float, local: float) -> str | None:
    """同一根收盘两个源的差怎么定级。

    两位小数的四舍五入在低价股上就值 0.5%+（3.86 → 3.84），所以**绝对差 ≤ 0.02 元
    一律放过**；相对差 >2% 是除权/拿错日子的级别（FAIL）；超过四舍五入但不到 2% 的
    算口径差（WARN）。
    """
    diff_abs = abs(price - local)
    if _rel_diff(price, local) > CLOSE_FAIL:
        return FAIL
    if diff_abs > 0.02:
        return WARN
    return None


def _finding(kind: str, severity: str, detail: str, *, code: str = "",
             close: float | None = None, prev_close: float | None = None,
             local_close: float | None = None) -> dict[str, Any]:
    return {"kind": kind, "severity": severity, "code": code, "detail": detail,
            "close": close, "prev_close": prev_close, "local_close": local_close}


def read_bars(data_dir: Path, code: str) -> dict[str, float] | None:
    """本地日线 `data/<板>/<code>.csv` → {date: close}；文件不存在返回 None。

    列口径：date,open,high,low,close,...（新→旧）。只取正收盘，坏行跳过。
    """
    path = Path(data_dir) / code[:2] / f"{code}.csv"
    if not path.is_file():
        return None
    bars: dict[str, float] = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines()[1:]:
        parts = line.split(",")
        if len(parts) < 5:
            continue
        day = parts[0].strip()
        close = _finite_positive(_to_float(parts[4]))
        if day and close is not None:
            bars[day] = close
    return bars


def _to_float(raw: Any) -> float | None:
    try:
        return float(str(raw).strip())
    except (TypeError, ValueError):
        return None


def previous_bar(bars: dict[str, float], trade_date: str) -> tuple[str, float] | None:
    """日期上紧邻 `trade_date` 的前一根（不是「昨天」，是上一交易日）。"""
    earlier = [d for d in bars if d < trade_date]
    if not earlier:
        return None
    day = max(earlier)
    return day, bars[day]


def baseline_index(payload: dict) -> tuple[dict[str, dict], list[str]]:
    """rows → ({code: row}, 重复 code 列表)。"""
    index: dict[str, dict] = {}
    dups: list[str] = []
    for row in payload.get("rows") or []:
        if not isinstance(row, dict):
            continue
        code = str(row.get("code") or "").strip()
        if not code:
            continue
        if code in index:
            dups.append(code)
            continue
        index[code] = row
    return index, dups


def selection_picks(payload: dict) -> list[dict]:
    """入选票 = consensus 列表（前向台账打分篮子就是它）。"""
    items = payload.get("consensus")
    return [it for it in items if isinstance(it, dict)] if isinstance(items, list) else []


def reconcile(trade_date: str, baseline: dict, selection: dict, *,
              archive_name: str = "?",
              data_dir: Path | None = None,
              bars_reader: Callable[[str], dict[str, float] | None] | None = None,
              check_local: bool = True) -> dict[str, Any]:
    """纯函数对账：返回 {findings, stats}。单测直接喂 dict，不碰磁盘。

    `bars_reader` 注入本地日线读取（测试传合成 bars）；`check_local=False` 跳过口径核对。
    """
    findings: list[dict[str, Any]] = []
    stats: dict[str, Any] = {"picks": 0, "covered": 0, "local_checked": 0, "prev_checked": 0,
                             "local_stale": 0, "local_missing": []}

    if str(baseline.get("trade_date") or "") != trade_date:
        findings.append(_finding(
            "BASELINE_DATE_MISMATCH", FAIL,
            f"基准价 trade_date={baseline.get('trade_date')!r}，本轮要核对 {trade_date}"))

    index, dups = baseline_index(baseline)
    for code in sorted(set(dups)):
        findings.append(_finding("BASELINE_DUP_CODE", FAIL,
                                 f"{code} 出现 {dups.count(code) + 1} 次，对账取哪一行不确定"))

    if archive_name not in ("?", "") and not archive_name.startswith(f"{trade_date}_"):
        findings.append(_finding("ARCHIVE_DATE_MISMATCH", FAIL,
                                 f"归档目录 {archive_name} 不是 {trade_date} 的"))
    meta = selection.get("evaluation_metadata") or {}
    signal_date = (meta.get("signal_date") if isinstance(meta, dict) else None)
    if signal_date and str(signal_date) != trade_date:
        findings.append(_finding("SIGNAL_DATE_MISMATCH", FAIL,
                                 f"归档 signal_date={signal_date}，不是 {trade_date}"))

    picks = selection_picks(selection)
    stats["picks"] = len(picks)
    if not picks:
        findings.append(_finding("PICKS_EMPTY", FAIL, "consensus 为空，没有可对账的入选票"))

    seen: dict[str, int] = {}
    for pick in picks:
        code = str(pick.get("code") or "").strip()
        if not code:
            findings.append(_finding("PICK_NO_CODE", FAIL, "consensus 里有一条没有 code"))
            continue
        seen[code] = seen.get(code, 0) + 1
        if seen[code] == 2:
            findings.append(_finding("PICK_DUP", WARN, f"{code} 在 consensus 里出现多次"))
        row = index.get(code)
        if row is None:
            findings.append(_finding("PICK_NO_BASELINE", FAIL,
                                     f"{code} 入选但基准价 rows 里没有这一行"))
            continue
        close = _finite_positive(row.get("close"))
        prev = _finite_positive(row.get("prev_close"))
        if close is None:
            findings.append(_finding("PICK_PRICE_MISSING", FAIL,
                                     f"{code} 入选但 close={row.get('close')!r}（缺失/0 都不能当基准）",
                                     code=code, prev_close=prev))
            continue
        stats["covered"] += 1
        if prev is None:
            findings.append(_finding("PICK_PREV_MISSING", WARN,
                                     f"{code} 入选但 prev_close={row.get('prev_close')!r}",
                                     code=code, close=close))
        if not check_local:
            continue
        bars = bars_reader(code) if bars_reader else (read_bars(data_dir, code) if data_dir else None)
        if bars is None:
            stats["local_missing"].append(code)
            continue
        local_close = bars.get(trade_date)
        if local_close is None:
            stats["local_stale"] += 1
        else:
            stats["local_checked"] += 1
            sev = _price_severity(close, local_close)
            if sev:
                findings.append(_finding("CLOSE_MISMATCH", sev,
                                         f"{code} 基准价 close={close} vs 本地 {trade_date} 收 {local_close}"
                                         f"（差 {_rel_diff(close, local_close):.2%}）",
                                         code=code, close=close, local_close=local_close))
        if prev is None:
            continue
        # prev_close 的核对与「当日 bar 有没有更新」无关：上一交易日的收盘本地早就有，
        # 所以数据还没更新时也照核（这正是 15:52 预置当天唯一能拿到的真样本）。
        prev_bar = previous_bar(bars, trade_date)
        if prev_bar is None:
            stats["local_missing"].append(f"{code}:prev")
            continue
        _, prev_local = prev_bar
        stats["prev_checked"] += 1
        sev_prev = _price_severity(prev, prev_local)
        if sev_prev:
            findings.append(_finding("PREV_CLOSE_MISMATCH", sev_prev,
                                     f"{code} 基准价 prev_close={prev} vs 本地上一交易日 {prev_bar[0]} 收"
                                     f" {prev_local}（差 {_rel_diff(prev, prev_local):.2%}）",
                                     code=code, prev_close=prev, local_close=prev_local))

    if stats["local_missing"]:
        sample = ", ".join(stats["local_missing"][:5])
        findings.append(_finding("LOCAL_BAR_MISSING", SKIP,
                                 f"{len(stats['local_missing'])} 只没有可核的本地日线（{sample}），口径跳过"))
    if stats["local_stale"]:
        findings.append(_finding("LOCAL_DATA_STALE", SKIP,
                                 f"{stats['local_stale']} 只本地日线还没有 {trade_date} 那根 bar"
                                 "（收盘后预置时数据没更新，22:30 后再核）"))
    return {"findings": findings, "stats": stats}


def _print_report(trade_date: str, baseline_path: Path, archive_name: str,
                  result: dict[str, Any], skipped: list[tuple[str, str]]) -> None:
    stats = result["stats"]
    fails = [f for f in result["findings"] if f["severity"] == FAIL]
    warns = [f for f in result["findings"] if f["severity"] == WARN]
    skips = [f for f in result["findings"] if f["severity"] == SKIP]
    verdict = "PASS" if not fails else "FAIL"
    print(f"{verdict} {trade_date}｜归档 {archive_name}｜基准价 {baseline_path.name}")
    print(f"  入选票 {stats['picks']}｜有基准价 {stats['covered']}/{stats['picks']}"
          f"｜当日收盘已核 {stats['local_checked']}"
          f"｜prev_close 已核 {stats['prev_checked']}"
          f"｜本地无当日 bar {stats['local_stale']}"
          f"｜无本地日线 {len(stats['local_missing'])}")
    if skipped:
        print(f"  跳过的非生产归档 {len(skipped)} 个：" +
              ", ".join(f"{n}({r})" for n, r in skipped[:4]))
    # 同类最多打 8 条：PICK_NO_BASELINE 一次可能上百条，逐条刷屏反而看不到「合计」。
    shown: dict[str, int] = {}
    for f in fails + warns + skips:
        kind = f["kind"]
        shown[kind] = shown.get(kind, 0) + 1
        if shown[kind] <= 8:
            print(f"  [{f['severity']}] {kind}｜{f['detail']}")
        elif shown[kind] == 9:
            print(f"  [{f['severity']}] {kind}｜…同类另有 {sum(1 for x in fails + warns + skips if x['kind'] == kind) - 8} 条（--json 看全）")
    print(f"  合计：FAIL {len(fails)}｜WARN {len(warns)}｜SKIP {len(skips)}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="基准价 ↔ selection.json 对账（只读）")
    ap.add_argument("--date", default=trade_date_today(), help="交易日（默认今天，上海时钟）")
    ap.add_argument("--baseline", default="", help="基准价文件（默认 data/forward/price_baseline_<date>.json）")
    ap.add_argument("--archive", default="", help="归档目录（默认当日最新生产归档）")
    ap.add_argument("--selections-dir", default="data/reports/selections", help="归档根目录")
    ap.add_argument("--data-dir", default="data", help="本地日线根目录")
    ap.add_argument("--no-local", action="store_true", help="跳过本地日线的 close/prev_close 口径核对")
    ap.add_argument("--json", action="store_true", help="输出机器可读 JSON")
    args = ap.parse_args(argv)

    baseline_path = Path(args.baseline) if args.baseline else baseline_path_for(args.date, ROOT / "data" / "forward")
    if not baseline_path.is_file():
        print(f"ABORT 基准价文件不存在：{baseline_path}（先跑 scripts/forward_price_baseline_prep.py）",
              file=sys.stderr)
        return 2
    try:
        baseline = load_json(baseline_path)
    except (OSError, ValueError) as exc:
        print(f"ABORT 基准价读不懂：{type(exc).__name__} {exc}", file=sys.stderr)
        return 2

    skipped: list[tuple[str, str]] = []
    if args.archive:
        archive = Path(args.archive)
        if not (archive / "selection.json").exists():
            print(f"ABORT 归档没有 selection.json：{archive}", file=sys.stderr)
            return 2
        reason = archive_skip_reason(archive)
        if reason:
            print(f"ABORT 传进来的是非生产归档（{reason}）：{archive.name}"
                  "——夹具池不是全市场，不能当对账对象", file=sys.stderr)
            return 2
    else:
        production, skipped = scan_production_archives(Path(args.selections_dir), args.date)
        if not production:
            print(f"ABORT {args.date} 的生产归档还没落盘（22:30 之前属预期）"
                  f"｜扫描 {args.selections_dir}，跳过 {len(skipped)} 个夹具"
                  + (f"（{skipped[0][0]}={skipped[0][1]}）" if skipped else ""),
                  file=sys.stderr)
            return 2
        archive = production[0]

    try:
        selection = load_json(archive / "selection.json")
    except (OSError, ValueError) as exc:
        print(f"ABORT 归档读不懂：{type(exc).__name__} {exc}", file=sys.stderr)
        return 2

    result = reconcile(args.date, baseline, selection, archive_name=archive.name,
                       data_dir=Path(args.data_dir), check_local=not args.no_local)
    _print_report(args.date, baseline_path, archive.name, result, skipped)

    if args.json:
        print(json.dumps({"date": args.date, "baseline": str(baseline_path),
                          "archive": str(archive), "skipped": skipped,
                          **result}, ensure_ascii=False, indent=2))
    return 0 if not any(f["severity"] == FAIL for f in result["findings"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
