"""首个 T+5 结算日（2026-12-14）前置三查：一条命令，结算前跑（q-647）。

为什么要这一步：`reports/paper_settle_dryrun_2026.md` 把首个 5 日兑现日钉在
2026-12-14（信号日 12-04 → 12-07 收盘入场，再满 5 根 bar）。兑现那天真正拖垮
证据链的不会是策略，而是三件环境/口径的事：

①**结算日是不是交易日**：12-14 若被休市表判成假日（或跨年落到没覆盖的年份、
   或干脆算错成 12-11），`pipeline.paper_ledger.settle` 会把「没到日子」写成
   `pending`，人看到「没出数」再去查，等于把一次 A 级证据兑现拖成返工。
②**持仓票是不是停牌**：停牌票在行情里是「缺 bar」或「成交量为 0」，台账的
   `settle` 会把它算成缺价（覆盖率不足 → `incomplete`）。必须在结算前点名哪只、
   缺哪几天，而不是等覆盖率闸门掉到 80% 以下才发现。
③**复权口径是否同源**：行情 CSV 是腾讯 qfq（前复权，见 `scripts/repair_kline_qfq.py`），
   台账 nav 由 `pipeline.paper_ledger.closes_for` 从同一批 CSV 取收盘价。只要
   ①窗口内出现越限的单日跳变（未复权除权/口径断裂），或 ②台账取价矩阵与 CSV
   逐值不等（取到了别的源/漏了票），nav 就是在拿两个基准价相减——数字看起来
   正常，实际已经失真。能拿到当日落盘的 `data/forward/price_baseline_YYYYMMDD.json`
   时，再用它的 `prev_close` 与 CSV 最后一根收盘对一次，把「同源」落实到外部读数上。

只读：不写台账、不改持仓、不改行情文件。产物只有 stdout、一份 JSON 读数与一份报告。

判据（任一异常 → rc=1，并明列标的与原因）::

    ① FAIL：结算日非交易日 / 年份未覆盖 / 与 5 日持有期算出的日期不一致（含显式传入的错日期）
    ② FAIL：行情文件缺失 / 文件里缺该有的交易日 / 成交量为 0 / 最后一根落后全池 ≥2 个交易日
       WAIT：行情还没到入场日（结算前跑属正常，不算异常）
    ③ FAIL：窗口内 |单日收益| 超过板块涨跌停上限 +0.5pp（疑似未复权）/ 同日重复 bar /
       非正收盘 / 台账取价矩阵缺票或与 CSV 逐值不等 / baseline 的 prev_close 与 CSV 收盘差 >0.2%

用法::

    python ops/q647_preflight.py                       # 默认读台账，自动算 5 日结算日
    python ops/q647_preflight.py --settle-date 2026-12-14
    python ops/q647_preflight.py --signal-date 2026-12-04 --horizon 5
    python ops/q647_preflight.py --json-out data/logs/x.json --report reports/y.md
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
# 从 ops/ 直接跑脚本时 sys.path[0] 是 ops/ 本身，而 `ops/queue.py` 会遮住标准库
# `queue`——`pipeline` 的 multiprocessing 一 import 就炸（ImportError: Empty）。
# 把脚本目录从搜索路径里摘掉，让 `queue` 解析回标准库。
_HERE = str(Path(__file__).resolve().parent)
while _HERE in sys.path:
    sys.path.remove(_HERE)

DEFAULT_LEDGER = PROJECT_ROOT / "data" / "reports" / "paper_ledger" / "paper_ledger.json"
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_JSON = PROJECT_ROOT / "data" / "logs" / "q647_preflight.json"
DEFAULT_REPORT = PROJECT_ROOT / "reports" / "q647_preflight.md"

DEFAULT_HORIZON = 5
LOOKBACK_TRADING_DAYS = 20        # 停牌回看窗：结算日之前最近 20 个交易日
ADJ_LOOKBACK_BARS = 60            # 复权跳变回看：最后 60 根 bar
LIMIT_TOLERANCE = 0.005           # 涨跌停上限 + 0.5pp（容纳收盘价取整造成的轻微越界）
BASELINE_TOL = 0.002              # baseline prev_close 与 CSV 收盘相对差容差

PASS, FAIL, SKIP, WAIT = "PASS", "FAIL", "SKIP", "WAIT"


# ── 板块涨跌停 / 交易日历 ────────────────────────────────────────────────────


def board_limit(code: str) -> float:
    """按代码段给单日涨跌幅上限：创业板/科创板 20%，北交所 30%，其余主板 10%。

    ST（5% 上限）拿不到名单，按主板 10% 处理——只会漏报 5~10% 的异动，不会误报。
    """
    code = str(code).strip()
    if code.startswith(("300", "301", "688", "689")):
        return 0.20
    if code.startswith(("8", "9")):
        return 0.30
    return 0.10


def _calendar_fns() -> tuple[Callable[[date], bool], Callable[[Any], str | None]]:
    from utils.trading_calendar import is_trading_day, year_provenance

    return is_trading_day, year_provenance


def next_trading_day(day: date, is_td: Callable[[date], bool]) -> date:
    """day 之后第一个交易日；最多看 15 个自然日，超出视为日历异常。"""
    probe = day
    for _ in range(15):
        probe += timedelta(days=1)
        if is_td(probe):
            return probe
    raise ValueError(f"{day} 之后 15 个自然日内找不到交易日，交易日历可疑")


def nth_trading_day_after(start: date, n: int, is_td: Callable[[date], bool]) -> date:
    """start 之后第 n 个交易日（start 本身不算）。"""
    if n <= 0:
        raise ValueError("n 必须为正")
    probe, seen = start, 0
    for _ in range(400):
        probe += timedelta(days=1)
        if is_td(probe):
            seen += 1
            if seen == n:
                return probe
    raise ValueError(f"{start} 之后 400 个自然日内数不满 {n} 个交易日")


def trading_days_between(start: date, end: date, is_td: Callable[[date], bool]) -> int:
    """(start, end] 之间的交易日数；end < start 返回 0（这里不做倒序记账）。"""
    if end <= start:
        return 0
    total, probe = 0, start
    while probe < end:
        probe += timedelta(days=1)
        total += int(is_td(probe))
    return total


def trading_days_back(end: date, n: int, is_td: Callable[[date], bool]) -> date:
    """end 之前（含 end 若为交易日）第 n 个交易日的起点。"""
    probe, seen = end, int(is_td(end))
    while seen < n:
        probe -= timedelta(days=1)
        seen += int(is_td(probe))
    return probe


# ── 台账读取 ─────────────────────────────────────────────────────────────────


def load_record(path: str | Path, signal_date: str | None = None) -> dict[str, Any]:
    """读 paper 台账里的一条记录；缺文件/空台账/无 picks 都抛 ValueError。"""
    p = Path(path)
    if not p.exists():
        raise ValueError(f"台账文件不存在：{p}")
    data = json.loads(p.read_text(encoding="utf-8"))
    records = data.get("records") or []
    if not records:
        raise ValueError(f"台账没有记录：{p}")
    if signal_date:
        matches = [r for r in records if str(r.get("signal_date")) == signal_date]
        if not matches:
            raise ValueError(f"台账里没有 signal_date={signal_date} 的记录")
        return matches[-1]
    return records[-1]


def expected_dates(record: dict[str, Any], horizon: int,
                   is_td: Callable[[date], bool]) -> dict[str, date]:
    signal = date.fromisoformat(str(record["signal_date"]))
    entry = next_trading_day(signal, is_td)
    settle = nth_trading_day_after(entry, horizon, is_td)
    return {"signal_date": signal, "entry_date": entry, "settle_date": settle}


# ── ① 结算日是否交易日 ──────────────────────────────────────────────────────


def check_calendar(record: dict[str, Any], settle_date: date, horizon: int,
                   is_td: Callable[[date], bool] | None = None,
                   provenance: Callable[[Any], str | None] | None = None) -> dict[str, Any]:
    if is_td is None or provenance is None:
        is_td, provenance = _calendar_fns()
    errs: list[str] = []
    expected = expected_dates(record, horizon, is_td)
    expected_settle = expected["settle_date"]
    day_is_td = is_td(settle_date)
    prov = provenance(settle_date)
    between = trading_days_between(expected["entry_date"], settle_date, is_td)
    if not day_is_td:
        errs.append(f"{settle_date} 不是交易日（周末/休市表），当日不会有收盘 bar")
    if prov is None:
        errs.append(f"{settle_date.year} 年不在交易日历覆盖范围内，无法判定")
    elif prov == "provisional":
        errs.append(f"{settle_date.year} 年休市表是 provisional 推算值，只能预排不能签字"
                    "（见 config/trading_calendar.json）")
    if settle_date != expected_settle:
        errs.append(f"结算日 {settle_date} 与台账口径算出的 {expected_settle} 不一致"
                    f"（信号日 {expected['signal_date']} → 入场 {expected['entry_date']} → 第 {horizon} 个交易日）")
    elif between != horizon:
        errs.append(f"入场 {expected['entry_date']} 到 {settle_date} 的交易日数为 {between}，"
                    f"不等于持有期 {horizon}")
    return {
        "id": "①",
        "title": "结算日是否交易日",
        "status": FAIL if errs else PASS,
        "settle_date": settle_date.isoformat(),
        "expected_settle_date": expected_settle.isoformat(),
        "signal_date": expected["signal_date"].isoformat(),
        "entry_date": expected["entry_date"].isoformat(),
        "is_trading_day": day_is_td,
        "weekday": settle_date.strftime("%A"),
        "provenance": prov or "uncovered",
        "trading_days_entry_to_settle": between,
        "horizon": horizon,
        "errors": errs,
        "detail": ("；".join(errs) if errs else
                   f"{settle_date} 是交易日（{settle_date.strftime('%A')}，休市表 {prov}），"
                   f"入场 {expected['entry_date']} 起第 {horizon} 个交易日"),
    }


# ── ② 停牌巡检 ──────────────────────────────────────────────────────────────


def _read_csv(path: Path) -> tuple[Any, str]:
    import pandas as pd

    if not path.exists():
        return None, f"文件不存在：{path}"
    try:
        df = pd.read_csv(path)
    except Exception as exc:  # noqa: BLE001 — 读失败要落盘成原因，不许吞
        return None, f"读取失败：{type(exc).__name__}: {exc}"
    if df.empty:
        return None, "文件为空"
    need = {"date", "close", "volume"}
    missing = need - set(df.columns)
    if missing:
        return None, f"缺列：{sorted(missing)}"
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.normalize()
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    df["volume"] = pd.to_numeric(df["volume"], errors="coerce")
    df = df.dropna(subset=["date"])
    return df, ""


def inspect_bars(codes: Sequence[dict[str, Any]], data_dir: str | Path,
                 entry_date: date, settle_date: date, pool_last: date | None,
                 is_td: Callable[[date], bool] | None = None,
                 lookback: int = LOOKBACK_TRADING_DAYS) -> dict[str, Any]:
    """逐票查停牌：文件/缺 bar/零成交/末根落后。返回行表与异常清单。"""
    if is_td is None:
        is_td, _ = _calendar_fns()
    rows: list[dict[str, Any]] = []
    anomalies: list[str] = []
    if pool_last is None:
        return {"rows": rows, "anomalies": ["全池没有任何可用行情，无法判定停牌"], "status": FAIL}

    lb_start = trading_days_back(pool_last, lookback, is_td)
    eff_end = min(settle_date, pool_last)
    window_start = entry_date

    for item in codes:
        code = str(item.get("code"))
        name = str(item.get("name") or "")
        path = Path(data_dir) / code[:2] / f"{code}.csv"
        df, err = _read_csv(path)
        row: dict[str, Any] = {"code": code, "name": name, "path": str(path), "exists": df is not None}
        if df is None:
            row.update({"status": FAIL, "reason": err, "missing_days": [], "zero_volume_days": [],
                        "last_bar": None, "lag_trading_days": None})
            rows.append(row)
            anomalies.append(f"{code}{name}：{err}")
            continue

        df = df.sort_values("date")
        dates = set(df["date"].dt.date)
        last_bar = max(dates)
        zero_vol = {d for d, v in zip(df["date"].dt.date, df["volume"]) if v == 0 or v != v}  # NaN 也算无成交
        row["last_bar"] = last_bar.isoformat()
        lag = trading_days_between(last_bar, pool_last, is_td) if last_bar < pool_last else 0
        row["lag_trading_days"] = lag

        lb_days = [d for d in _iter_trading(lb_start, pool_last, is_td)]
        win_days = [d for d in _iter_trading(window_start, eff_end, is_td)]
        lb_missing = [d for d in lb_days if d not in dates]
        win_missing = [d for d in win_days if d not in dates]
        zv = sorted(d for d in zero_vol if d in set(lb_days) | set(win_days))
        row.update({
            "missing_days": [d.isoformat() for d in lb_missing + win_missing],
            "zero_volume_days": [d.isoformat() for d in zv],
            "n_bars": int(len(df)),
        })
        reasons = []
        if lb_missing or win_missing:
            miss_all = lb_missing + win_missing
            reasons.append(f"缺 {len(miss_all)} 个交易日 bar（{miss_all[0]}~{miss_all[-1]}）")
        if zv:
            reasons.append(f"{len(zv)} 个零成交量日（{zv[0]}…）")
        if lag >= 2:
            reasons.append(f"末根 {last_bar} 落后全池 {lag} 个交易日")
        if reasons:
            row["status"] = FAIL
            row["reason"] = "；".join(reasons)
            anomalies.append(f"{code}{name}：{row['reason']}")
        elif win_days == [] and eff_end < window_start:
            row["status"] = WAIT
            row["reason"] = (f"行情截止 {pool_last}，入场日 {entry_date} 尚未落盘"
                             f"（结算前跑属正常，不算异常）")
        else:
            row["status"] = PASS
            row["reason"] = f"回看 {len(lb_days)} 日无缺 bar/零成交"
        rows.append(row)

    return {"rows": rows, "anomalies": anomalies,
            "status": FAIL if anomalies else PASS,
            "lookback_window": [lb_start.isoformat(), pool_last.isoformat()],
            "settlement_window": ([window_start.isoformat(), eff_end.isoformat()]
                                  if eff_end >= window_start else
                                  [window_start.isoformat(), None]),
            "window_not_started": eff_end < window_start}


def _iter_trading(start: date, end: date, is_td: Callable[[date], bool]):
    if start > end:
        return
    probe = start
    while probe <= end:
        if is_td(probe):
            yield probe
        probe += timedelta(days=1)


# ── ③ 复权口径 ──────────────────────────────────────────────────────────────


def inspect_adjustment(codes: Sequence[dict[str, Any]], data_dir: str | Path,
                       pool_last: date | None, entry_date: date,
                       lookback_bars: int = ADJ_LOOKBACK_BARS) -> dict[str, Any]:
    """逐票查复权口径：越限跳变/重复日/非正收盘，并核对台账取价矩阵与 CSV 同源。"""
    rows: list[dict[str, Any]] = []
    anomalies: list[str] = []
    for item in codes:
        code = str(item.get("code"))
        name = str(item.get("name") or "")
        path = Path(data_dir) / code[:2] / f"{code}.csv"
        df, err = _read_csv(path)
        if df is None:
            rows.append({"code": code, "name": name, "status": FAIL, "reason": err,
                         "max_abs_return": None, "max_return_date": None, "limit": board_limit(code)})
            continue  # 缺文件已由 ② 记一次，这里不重复计异常
        df = df.sort_values("date")
        dup = int(df["date"].duplicated().sum())
        bad_close = int((~df["close"].gt(0)).sum())
        if pool_last is not None:
            df = df[df["date"].dt.date <= pool_last]
        win = df.tail(lookback_bars)
        rets = win["close"].pct_change()
        limit = board_limit(code)
        max_abs = float(rets.abs().max()) if len(rets.dropna()) else 0.0
        max_idx = rets.abs().idxmax() if len(rets.dropna()) else None
        max_date = str(win.loc[max_idx, "date"].date()) if max_idx is not None else None
        # 未复权除权会产生「腰斩 + 次日回补」两腿越限，所以列全部越限日，首日才是接缝日
        exceed = rets[rets.abs() > limit + LIMIT_TOLERANCE]
        exceed_days = [str(win.loc[i, "date"].date()) for i in exceed.index]
        reasons = []
        if dup:
            reasons.append(f"同日重复 bar {dup} 行（多口径混写）")
        if bad_close:
            reasons.append(f"{bad_close} 行收盘价非正")
        if len(exceed_days):
            reasons.append(f"{exceed_days[0]} 起 {len(exceed_days)} 个交易日越限"
                           f"（最大 {max_abs:+.1%} > 板块上限 {limit:.0%}+{LIMIT_TOLERANCE:.1%}，"
                           "疑似未复权除权/口径断裂）")
        rows.append({
            "code": code, "name": name, "status": FAIL if reasons else PASS,
            "reason": "；".join(reasons) if reasons else
            f"近 {len(win)} 根最大单日 {max_abs:.2%} ≤ 上限 {limit:.0%}+容差",
            "max_abs_return": round(max_abs, 6),
            "max_return_date": (exceed_days[0] if exceed_days else max_date),
            "exceed_days": exceed_days,
            "limit": limit, "dup_dates": dup, "bad_close": bad_close,
        })
        anomalies.extend(f"{code}{name}：{r}" for r in reasons)

    nav = nav_source_check(codes, data_dir, anomalies)
    return {"rows": rows, "anomalies": anomalies, "nav_source": nav,
            "status": FAIL if anomalies else PASS}


def nav_source_check(codes: Sequence[dict[str, Any]], data_dir: str | Path,
                     anomalies: list[str], tol: float = 1e-9) -> dict[str, Any]:
    """台账 nav 的取价矩阵（`closes_for`）必须与 CSV 逐值相等，且一票不少。"""
    import numpy as np
    import pandas as pd

    from pipeline.paper_ledger import closes_for

    wanted = [str(c.get("code")) for c in codes]
    matrix = closes_for(wanted, Path(data_dir))
    if matrix is None or matrix.empty:
        anomalies.append("台账取价矩阵为空：closes_for 读不到任何持仓行情")
        return {"status": FAIL, "reason": "取价矩阵为空", "n_columns": 0, "n_wanted": len(wanted)}
    missing = [c for c in wanted if c not in matrix.columns]
    if missing:
        anomalies.append(f"台账取价矩阵缺 {len(missing)} 票：{','.join(missing)}"
                         "（nav 会把它们静默踢出等权）")
    compared, mismatched = 0, []
    for item in codes:
        code = str(item.get("code"))
        if code not in matrix.columns:
            continue
        df, err = _read_csv(Path(data_dir) / code[:2] / f"{code}.csv")
        if df is None:
            continue
        own = pd.Series(df["close"].to_numpy(), index=pd.to_datetime(df["date"]))
        own = own[~own.index.duplicated(keep="last")]
        other = matrix[code].dropna()
        joined = pd.concat([own.rename("csv"), other.rename("nav")], axis=1, join="inner").dropna()
        if joined.empty:
            continue
        deltas = np.abs(joined["csv"] - joined["nav"])
        compared += len(joined)
        if float(deltas.max()) > tol:
            day = joined.index[deltas.idxmax()].date().isoformat()
            mismatched.append(f"{code}@{day} 差 {float(deltas.max()):.6g}")
    if mismatched:
        anomalies.append(f"台账 nav 与 CSV 收盘不同源：{len(mismatched)} 处（{mismatched[0]}）")
    return {
        "status": FAIL if (missing or mismatched) else PASS,
        "reason": ("缺票/逐值不等" if (missing or mismatched)
                   else f"{len(wanted)} 票、{compared} 个交点逐值相等（容差 {tol:g}）"),
        "n_columns": int(matrix.shape[1]), "n_wanted": len(wanted),
        "missing": missing, "mismatched": mismatched, "compared_points": compared,
    }


def baseline_check(codes: Sequence[dict[str, Any]], data_dir: str | Path,
                   entry_date: date, baseline_dir: Path,
                   tol: float = BASELINE_TOL) -> dict[str, Any]:
    """外部读数对账：`price_baseline_<entry>.json` 的 prev_close 应等于 CSV 入场前最后一根收盘。

    baseline 是 15:5x 从腾讯实时行情抓的、`prev_close` 是交易所昨收；CSV 是腾讯 qfq 历史。
    两者在同一天的价格必须一致（除权日当天除外），不一致就说明复权基准或数据源已分叉。
    """
    path = Path(baseline_dir) / f"price_baseline_{entry_date:%Y%m%d}.json"
    if not path.exists():
        return {"status": SKIP, "path": str(path),
                "reason": f"入场日 {entry_date} 的 baseline 还没落盘（22:30 链产物），本次跳过外部对账"}
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = {str(r.get("code")): r for r in (data.get("rows") or []) if isinstance(r, dict)}
    mismatched, not_in_baseline, compared = [], [], 0
    for item in codes:
        code = str(item.get("code"))
        if code not in rows:
            not_in_baseline.append(code)
            continue
        prev = rows[code].get("prev_close")
        if prev is None:
            not_in_baseline.append(code)
            continue
        df, err = _read_csv(Path(data_dir) / code[:2] / f"{code}.csv")
        if df is None:
            continue
        df = df[df["date"].dt.date < entry_date].sort_values("date")
        if df.empty:
            continue
        own = float(df["close"].iloc[-1])
        compared += 1
        rel = float(prev) / own - 1
        if abs(rel) > tol:
            mismatched.append(f"{code} prev_close={prev} vs CSV 末根 {own}（差 {rel:+.2%}）")
    status = FAIL if (mismatched or not_in_baseline) else PASS
    reasons = []
    if mismatched:
        reasons.append(f"{len(mismatched)} 票 prev_close 与 CSV 收盘不一致（{mismatched[0]}）")
    if not_in_baseline:
        reasons.append(f"{len(not_in_baseline)} 票不在 baseline 里：{','.join(not_in_baseline[:5])}")
    return {
        "status": status, "path": str(path), "trade_date": data.get("trade_date"),
        "collected_at": data.get("collected_at"),
        "reason": ("；".join(reasons) if reasons else
                   f"{compared} 票 prev_close 与 CSV 入场前末根收盘一致（容差 {tol:.1%}）"),
        "compared": compared, "mismatched": mismatched, "not_in_baseline": not_in_baseline,
    }


# ── 编排与渲染 ───────────────────────────────────────────────────────────────


def _summarize_suspension(susp: dict[str, Any], picks: Sequence[dict[str, Any]],
                          entry: date, settle: date) -> str:
    rows = susp.get("rows") or []
    if not rows:
        return "没有可判定的持仓行情"
    fail = [r for r in rows if r["status"] == FAIL]
    wait = [r for r in rows if r["status"] == WAIT]
    lb = susp.get("lookback_window") or ["—", "—"]
    detail = (f"回看 {lb[0]}~{lb[1]}：{len(rows)} 只里缺 bar/零成交 {len(fail)} 只")
    if wait:
        detail += (f"；{len(wait)} 只处于「行情未到入场日 {entry}」的等待态"
                   f"（行情截至 {lb[1]}，结算窗尚未开启，结算前跑属正常）")
    if fail:
        detail += f"；异常：{fail[0]['code']} {fail[0].get('reason')}"
    return detail


def _summarize_adjustment(adj: dict[str, Any], picks: Sequence[dict[str, Any]]) -> str:
    rows = adj.get("rows") or []
    nav = adj.get("nav_source") or {}
    bad = [r for r in rows if r["status"] == FAIL]
    max_ret = max((r.get("max_abs_return") or 0.0) for r in rows) if rows else 0.0
    detail = (f"{len(rows)} 只近 60 根最大单日 {max_ret:.2%}，越限 {len(bad)} 只"
              f"；nav 同源 {nav.get('status', PASS)}：{nav.get('reason', '—')}")
    if bad:
        detail += f"；首例 {bad[0]['code']} {bad[0].get('reason')}"
    return detail


def run(ledger_path: str | Path = DEFAULT_LEDGER, data_dir: str | Path = DEFAULT_DATA_DIR,
        settle_date: date | None = None, signal_date: str | None = None,
        horizon: int = DEFAULT_HORIZON,
        baseline_dir: Path | None = None) -> dict[str, Any]:
    is_td, prov = _calendar_fns()
    payload: dict[str, Any] = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "ledger": str(ledger_path), "data_dir": str(data_dir), "horizon": horizon,
        "ok": False, "rc": 1,
    }
    try:
        record = load_record(ledger_path, signal_date)
    except Exception as exc:  # noqa: BLE001 — 台账读不了就是 rc=1，原因写进报告
        payload.update({"error": f"{type(exc).__name__}: {exc}", "items": []})
        return payload

    picks = [p for p in (record.get("picks") or []) if str(p.get("code", "")).strip()]
    if not picks:
        payload.update({"error": "台账记录里没有 picks", "items": []})
        return payload

    expected = expected_dates(record, horizon, is_td)
    effective_settle = settle_date or expected["settle_date"]
    cal = check_calendar(record, effective_settle, horizon, is_td, prov)

    pool_last: date | None = None
    for item in picks:
        df, _ = _read_csv(Path(data_dir) / str(item["code"])[:2] / f"{item['code']}.csv")
        if df is None or df.empty:
            continue
        last = max(df["date"].dt.date)
        pool_last = last if pool_last is None else max(pool_last, last)

    susp = inspect_bars(picks, data_dir, expected["entry_date"], effective_settle, pool_last, is_td)
    adj = inspect_adjustment(picks, data_dir, pool_last, expected["entry_date"])
    base = baseline_check(picks, data_dir, expected["entry_date"],
                          baseline_dir or (Path(data_dir) / "forward"))

    susp_detail = _summarize_suspension(susp, picks, expected["entry_date"], effective_settle)
    adj_detail = _summarize_adjustment(adj, picks)

    items = [cal,
             {"id": "②", "title": "持仓标的是否停牌", "detail": susp_detail,
              **{k: v for k, v in susp.items() if k != "id"}},
             {"id": "③", "title": "复权口径是否同源", "detail": adj_detail,
              **{k: v for k, v in adj.items() if k != "id"}},
             {"id": "③b", "title": "外部读数 prev_close 对账", **base}]
    payload.update({
        "signal_date": record.get("signal_date"),
        "settle_date": effective_settle.isoformat(),
        "entry_date": expected["entry_date"].isoformat(),
        "n_picks": len(picks),
        "pool_last_bar": pool_last.isoformat() if pool_last else None,
        "items": items,
    })
    payload["ok"] = all(i["status"] != FAIL for i in items)
    payload["rc"] = 0 if payload["ok"] else 1
    return payload


def _status_cell(status: str) -> str:
    return f"**{status}**" if status == FAIL else status


def render(payload: dict[str, Any]) -> str:
    lines = [
        "# 首个 T+5 结算日前置三查（q-647）",
        "",
        "> 自动生成，勿手改。重跑：`.venv\\Scripts\\python.exe ops/q647_preflight.py`",
        f"> 生成时间：{payload['generated_at']}｜台账 `{payload['ledger']}`"
        f"｜行情 `{payload['data_dir']}`｜持有期 {payload['horizon']} 日",
        "> 只读：不写台账、不改持仓、不改行情文件。",
        "",
    ]
    if payload.get("error"):
        lines += [f"## 结论：**FAIL（读不了台账）**", "", f"- {payload['error']}", ""]
        return "\n".join(lines) + "\n"

    verdict = "PASS（可以按 5 日口径结算）" if payload["ok"] else "FAIL（先处置下表异常，别结算）"
    lines += [
        f"## 结论：{verdict}",
        "",
        f"- 信号日 {payload['signal_date']} → 入场 {payload['entry_date']} → 结算 {payload['settle_date']}"
        f"｜持仓 {payload['n_picks']} 只｜全池最新 bar {payload['pool_last_bar']}",
        "",
    ]
    for item in payload["items"]:
        lines.append(f"### {item['id']} {item['title']}：{_status_cell(item['status'])}")
        lines.append("")
        lines.append(f"{item.get('detail') or item.get('reason') or '—'}")
        if item.get("errors"):
            lines += ["", "异常："] + [f"- {e}" for e in item["errors"]]
        if item.get("anomalies"):
            lines += ["", "异常（明细）："] + [f"- {a}" for a in item["anomalies"]]
        lines.append("")

        if item["id"] == "①":
            lines += ["| 项 | 值 |", "|---|---|",
                      f"| 结算日 | {item['settle_date']}（{item['weekday']}） |",
                      f"| 是交易日 | {'是' if item['is_trading_day'] else '否'} |",
                      f"| 休市表来源 | {item['provenance']} |",
                      f"| 入场 → 结算交易日数 | {item['trading_days_entry_to_settle']}（要求 {item['horizon']}） |",
                      f"| 台账口径应为 | {item['expected_settle_date']} |", ""]
        elif item["id"] == "②":
            win = item["settlement_window"]
            win_txt = (f"{win[0]}~{win[1]}" if win[1] else f"{win[0]} 起（行情未到，窗未开）")
            lines += [f"回看窗 {item['lookback_window'][0]}~{item['lookback_window'][1]}"
                      f"｜结算窗 {win_txt}", "",
                      "| 代码 | 名称 | 状态 | 末根 bar | 落后(交易日) | 缺 bar | 零成交 | 说明 |",
                      "|---|---|---|---|---|---|---|---|"]
            for r in item["rows"]:
                lines.append(f"| {r['code']} | {r['name']} | {_status_cell(r['status'])} | {r.get('last_bar') or '—'} "
                             f"| {r.get('lag_trading_days') if r.get('lag_trading_days') is not None else '—'} "
                             f"| {len(r.get('missing_days') or [])} | {len(r.get('zero_volume_days') or [])} "
                             f"| {r.get('reason') or r.get('detail') or '—'} |")
            lines.append("")
        elif item["id"] == "③":
            nav = item.get("nav_source") or {}
            lines += ["| 代码 | 名称 | 状态 | 近 60 根最大单日 | 上限 | 说明 |", "|---|---|---|---|---|---|"]
            for r in item["rows"]:
                mv = f"{r['max_abs_return']:+.2%}" if isinstance(r.get("max_abs_return"), (int, float)) else "—"
                lines.append(f"| {r['code']} | {r['name']} | {_status_cell(r['status'])} | {mv} "
                             f"| {r['limit']:.0%} | {r.get('reason') or '—'} |")
            lines += ["", f"**nav 同源**：{_status_cell(nav.get('status', FAIL))}｜{nav.get('reason', '—')}"
                      f"（矩阵 {nav.get('n_columns')}/{nav.get('n_wanted')} 列）", ""]
        elif item["id"] == "③b":
            lines += ["| 项 | 值 |", "|---|---|",
                      f"| baseline | `{item.get('path')}` |",
                      f"| trade_date | {item.get('trade_date') or '—'} |",
                      f"| collected_at | {item.get('collected_at') or '—'} |",
                      f"| 比对票数 | {item.get('compared', 0)} |", ""]

    lines += [
        "## 12-14 当天怎么跑（一条命令闸门，后面才是结算）",
        "",
        "1. 收盘后（≥16:00，日线已更新）先跑本预检：`\\.venv\\Scripts\\python.exe ops/q647_preflight.py`。"
        "rc=0 只证明三件环境/口径的事没问题，**不代表已经有收益**。",
        "2. rc=0 且 ② 从 WAIT 变成 PASS（结算窗 "
        f"{payload.get('entry_date')}~{payload.get('settle_date')} 的 5 根 bar 都到了），"
        "再跑 `\\.venv\\Scripts\\python.exe scripts/paper_ledger.py --settle-only`。",
        "3. 结算后核对：`entry_date` 必须是 "
        f"{payload.get('entry_date')}、`exit_date` 必须是 {payload.get('settle_date')}、"
        "`n_priced ≥ 24`（80% 覆盖率闸门）；若仍是 `pending（已过 4）`，先查行情是不是只到 12-11。",
        "4. rc=1 时不要靠改预期值修绿：①看休市表/年份覆盖，②看本报告 ② 表点名的那只票停在哪天，"
        "③看 ③ 表越限日与 nav 同源结论。",
        "",
        "## 口径与局限（写清不藏）",
        "",
        "- 交易日判定只认 `config/trading_calendar.json`；2027 年是 provisional 推算值，"
        "本脚本会把它标成 FAIL 提醒「不能签字」，而不是静默当交易日。",
        "- 停牌用「缺 bar / 成交量为 0 / 末根落后全池 ≥2 个交易日」三态判定；"
        "结算前跑时行情还没到入场日，②记 WAIT（不算异常），到点重跑才会真正判定。",
        "- 复权一致性是**上限跳变启发式**：没有除权除息事件表，没法反证「没调整过」；"
        "只能抓「单日超过板块涨跌停上限 +0.5pp」这类只可能来自未复权除权/口径混写的跳变。"
        "真正的同源证据是 `closes_for` 与 CSV 逐值相等 + baseline `prev_close` 与 CSV 收盘相等这两条。",
        "- 复权口径 = 腾讯 qfq 前复权（`scripts/repair_kline_qfq.py` 的修复口径），"
        "台账 nav 与回测都用这批 CSV；本脚本不重算 nav，也不改台账。",
        f"- 退出码：0 = 三查全 PASS（WAIT/SKIP 不算异常）；1 = 任一 FAIL。",
        "",
    ]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="首个 T+5 结算日前置三查（只读）")
    parser.add_argument("--ledger", default=str(DEFAULT_LEDGER))
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--signal-date", default=None, help="指定台账记录；默认最后一条")
    parser.add_argument("--settle-date", default=None, help="YYYY-MM-DD；默认按台账+日历算")
    parser.add_argument("--horizon", type=int, default=DEFAULT_HORIZON)
    parser.add_argument("--json-out", default=str(DEFAULT_JSON))
    parser.add_argument("--report", default=str(DEFAULT_REPORT))
    args = parser.parse_args(argv)

    settle = date.fromisoformat(args.settle_date) if args.settle_date else None
    payload = run(args.ledger, args.data_dir, settle, args.signal_date, args.horizon)

    if payload.get("error"):
        print(f"[FAIL] q647_preflight：{payload['error']}")
    else:
        for item in payload["items"]:
            print(f"[{item['status']}] {item['id']} {item['title']}: "
                  f"{item.get('detail') or item.get('reason') or '—'}")
            for a in (item.get("errors") or [])[:5]:
                print(f"  ! {a}")
            for a in (item.get("anomalies") or [])[:10]:
                print(f"  ! {a}")
        print(f"结论：{'PASS' if payload['ok'] else 'FAIL'}（rc={payload['rc']}）")

    json_path = Path(args.json_out)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report = Path(args.report)
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(render(payload), encoding="utf-8")
    print(f"写入 {json_path} / {report}")
    return int(payload["rc"])


if __name__ == "__main__":
    raise SystemExit(main())
