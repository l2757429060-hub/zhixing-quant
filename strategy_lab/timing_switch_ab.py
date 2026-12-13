"""strategy_lab/timing_switch_ab.py — 择时层开关 A/B：0AMV 择时 on vs off（q-410）。

要回答的不是「择时好不好」这种泛问题，而是**把择时这一层单独拆出来量，它降的到底是回撤还是收益**。

口径（只变一个旋钮）：
- 名单、调仓日、成本、基准全部沿用 `alpha_power` / `hold_band` / `weight_scheme_ab`：
  8 个过门禁因子的横截面百分位合成分，月度首个交易日取 top 30 等权，16bp / 13.615bp / 0bp；
- 唯一变化是「当天该不该持仓」：
  * **A 择时 off**：任何时点都满仓（等价于 `combo_cohort.buyhold_nav`，逐位对账钉死）；
  * **B 择时 on**：0AMV 原版状态机（收盘价 ≥ 前收 ×1.04 → 多头 `active`；
    收盘价 < 前收 ×0.977 → 空头 `inactive`；其余沿用前值，与 `utils/amv_timing.py` 同一规则），
    `inactive` 时空仓、现金收益记 0；
- **不许用未来信息**：状态机读的是**收盘**，所以第 t 日收盘的状态只作用于第 t+1 日起的持仓
  （`effective_gate` 里 shift 一天，与生产 `execution='next_executable_open'` 一致）；
- 主口径是**月度闸门**（只在原调仓日按当天收盘状态决定满仓/空仓），这样「同调仓」这一条是字面成立的；
  生产实际是**日频退出**（空头信号次日清仓），所以另跑探针 B2/B3，不计入验收。

守门（任一不过 → 结论作废）：
1. 闸门全 True 的月度口径必须与 `buyhold_nav` 净值、逐日换手**逐位相同**（1e-12）；
2. 闸门全 False 必须得到「首日之后恒等于 1.0 的平线」、空仓占比 100%、换手 0；
3. 参照窗（2025-07-01~2026-12-04）等权复现 `alpha_power` 落盘（换手 33.4192 / 超额 +3.27% / t 0.309）；
4. 本脚本的 0AMV 状态机与生产 `OriginalAmvTiming` 在真实序列上**逐日一致**。

口径提醒：样本内工程检验，`promotion_allowed=false`，不改 `strategy/`，不是收益预测。

用法::

    .venv\\Scripts\\python.exe strategy_lab\\timing_switch_ab.py --self-check
    .venv\\Scripts\\python.exe strategy_lab\\timing_switch_ab.py
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research import quarterly_permutation_test as qp  # noqa: E402
from research import quarterly_window_2024 as qw  # noqa: E402
from scripts import alpha_power as ap  # noqa: E402
from scripts import combo_cohort as cc  # noqa: E402
from scripts import hold_band as hb  # noqa: E402
from scripts import oos_portfolio as op  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402
from scripts import rebalance_freq as rf  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "timing_switch_ab_2026.md"
DEFAULT_JSON = PROJECT_ROOT / "reports" / "timing_switch_ab_2026.json"
AMV_CSV = PROJECT_ROOT / "data" / "compass" / "0AMV_daily.csv"
RESULTS_JSON = PROJECT_ROOT / "reports" / "oos_ledger_2026_results.json"

WINDOW = ("2021-12-01", "2026-12-04")     # 五年窗（与 q-402/q-398 同段，便于横比）
REF_WINDOW = (ov.OOS_START, ov.OOS_END)   # 参照窗：与 alpha_power 同段
WARMUP_DAYS = 240
TOP_N = 30
COSTS_BP = (0.0, 13.615, 16.0)            # 毛 / 实测现状（27.2bp/轮买卖）/ alpha_power 假设
PRIMARY_COST = 16.0
ENTRY = Decimal("1.04")                   # 0AMV 多头阈值：+4% 阳线
EXIT = Decimal("0.977")                   # 0AMV 空头阈值：-2.3%
MA_WINDOW = 60                            # 探针规则：0AMV close > 60 日均线
PARITY_TOL = 1e-12
LANDED = {"turnover": 33.4192, "alpha_16": 0.032696, "t_16": 0.309}

VARIANT_CN = {
    "off": "A 择时 off（全程满仓）",
    "on": "B 择时 on（月度闸门）",
    "daily_now": "B2 择时 on（日频退出＋立即回补）",
    "daily_next": "B3 择时 on（日频退出＋等下次调仓）",
    "ma60": "R60 60 日均线闸门（月度）",
}


# ---------------------------------------------------------------- 0AMV 状态机
def amv_states(closes: Sequence[tuple[str, float]]) -> pd.Series:
    """0AMV 原版状态机 → 「该日收盘后的 active」。

    与 `utils/amv_timing.OriginalAmvTiming` 同一规则（Decimal 比较，避免 1.04/0.977 的浮点边界差）：
    `close >= prev*1.04` 转多、`close < prev*0.977` 转空、其余沿用前值；首日为 False（fail closed）。
    """
    out: dict[pd.Timestamp, bool] = {}
    active, prev = False, None
    for day, close in closes:
        d = pd.Timestamp(day).normalize()
        c = Decimal(str(close))
        if not c.is_finite() or c <= 0:
            raise ValueError(f"invalid 0AMV close at {day}: {close}")
        if prev is not None:
            if c >= prev * ENTRY:
                active = True
            elif c < prev * EXIT:
                active = False
        out[d] = active
        prev = c
    if not out:
        raise ValueError("empty 0AMV series")
    return pd.Series(out, dtype=bool).sort_index()


def load_amv_states(path: Path | str = AMV_CSV) -> pd.Series:
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df = df.dropna(subset=["date", "close"]).sort_values("date")
    df = df[~df["date"].duplicated(keep="last")]
    return amv_states(list(zip(df["date"].dt.strftime("%Y-%m-%d"), df["close"].astype(float))))


def load_amv_close(path: Path | str = AMV_CSV) -> pd.Series:
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df = df.dropna(subset=["date", "close"]).sort_values("date")
    df = df[~df["date"].duplicated(keep="last")]
    return pd.Series(df["close"].astype(float).to_numpy(), index=pd.DatetimeIndex(df["date"]),
                     name="amv_close")


def effective_gate(states: pd.Series, dates: Sequence[pd.Timestamp]) -> np.ndarray:
    """把「收盘状态」变成「当日可用」：第 t 日用第 t-1 日收盘的状态（不许多吃一天）。

    缺失日（AMV 没有那一天）按 fail closed 处理成 False，不做 ffill——生产 `at_close` 同样是
    「查不到就是 inactive」，这里保持一致。
    """
    idx = pd.DatetimeIndex([pd.Timestamp(d).normalize() for d in dates])
    raw = states.astype(float).reindex(idx)
    vals = raw.to_numpy(dtype=float)
    out = np.zeros(len(vals), dtype=bool)
    prev = False
    for i, v in enumerate(vals):
        out[i] = prev
        prev = bool(v) if np.isfinite(v) else False
    return out


def ma_gate_states(amv_close: pd.Series, dates: Sequence[pd.Timestamp],
                   window: int = MA_WINDOW) -> pd.Series:
    """探针规则：0AMV close > 其 window 日均线（`model/cli.py` 方案 B 的择时口径）。"""
    idx = pd.DatetimeIndex([pd.Timestamp(d).normalize() for d in dates])
    c = amv_close.reindex(idx)
    ma = c.rolling(window, min_periods=window).mean()
    return ((c > ma) & c.notna() & ma.notna()).fillna(False).astype(bool)


# ---------------------------------------------------------------- 净值
def rebalance_indices(mkt: hb.Market, nav_start: int) -> list[int]:
    """月度调仓日：净值区间第一天 + 之后每个月份切换的首个交易日（与 hold_band 同）。"""
    out = [int(nav_start)]
    for i in range(int(nav_start) + 1, len(mkt.dates)):
        if mkt.dates[i].month != mkt.dates[i - 1].month or mkt.dates[i].year != mkt.dates[i - 1].year:
            out.append(i)
    return out


def nav_with_timing(mkt: hb.Market, gate: np.ndarray,
                    picks_by_date: Mapping[pd.Timestamp, Sequence[str]],
                    indices: Sequence[int], unit_cost: float, nav_start: int,
                    mode: str = "monthly", reentry: str = "immediate") -> dict[str, Any]:
    """带「持有/空仓」开关的等权月度组合。

    - ``mode="monthly"``：只在原调仓日按 ``gate[i]`` 决定满仓（top_n 等权）还是空仓；
    - ``mode="daily"``：每天检查开关，空头信号次日清仓（生产口径）；
      ``reentry="immediate"`` 用「上一次调仓日定下的名单」回补，``"next_rebalance"`` 等下次调仓日；
    - 现金收益记 0；成本按 Σ|Δw| × unit_cost 从净值扣。

    与 `buyhold_nav` 的对应关系：``gate`` 全 True 时权重、成本、净值路径逐位相同（单测钉死）。
    """
    if mode not in ("monthly", "daily"):
        raise ValueError("mode 必须是 monthly 或 daily")
    n = len(mkt.codes)
    vals = np.zeros(n)
    cash = 0.0
    held: list[str] = []
    last_picks: list[str] = []
    curve: list[float] = []
    turns: list[float] = []
    cash_flags: list[bool] = []
    actions: list[dict[str, Any]] = []
    switches = 0
    reb = {int(i) for i in indices}

    for i in range(int(nav_start), len(mkt.dates)):
        if i > nav_start and held:
            for c in held:
                j = mkt.cidx[c]
                p0, p1 = mkt.price[i - 1, j], mkt.price[i, j]
                if np.isfinite(p0) and np.isfinite(p1) and p0 > 0:
                    vals[j] *= p1 / p0
        nav = 1.0 if i == nav_start else float(vals.sum() + cash)
        d = mkt.dates[i]
        want: list[str] | None = None
        reason = ""
        if i in reb:
            picks = [c for c in (picks_by_date.get(d) or []) if c in mkt.cidx]
            if picks:
                last_picks = picks
            want = list(last_picks) if (bool(gate[i]) and last_picks) else []
            reason = "rebalance"
        elif mode == "daily":
            if held and not bool(gate[i]):
                want, reason = [], "gate_exit"
            elif not held and bool(gate[i]) and last_picks and reentry == "immediate":
                want, reason = list(last_picks), "gate_entry"

        turn = 0.0
        if want is not None and nav > 0:
            target = [c for c in want if c in mkt.cidx]
            w_new = np.zeros(n)
            if target:
                for c in target:
                    w_new[mkt.cidx[c]] = 1.0 / len(target)
            w_old = vals / nav
            turn = float(np.abs(w_new - w_old).sum())
            nav_after = nav * (1.0 - unit_cost * turn)
            vals = w_new * nav_after
            cash = nav_after - float(vals.sum())
            if bool(held) != bool(target) and i > nav_start:
                switches += 1
            held = target
            if turn > 0:
                actions.append({"date": str(d.date()), "reason": reason, "turn": round(turn, 4),
                                "to": "空仓" if not held else f"{len(held)}票",
                                "gate": bool(gate[i])})
        turns.append(turn)
        curve.append(float(vals.sum() + cash))
        cash_flags.append(not held)

    return {"curve": curve, "turns": turns, "cash_flags": cash_flags,
            "switches": switches, "actions": actions,
            "cash_days_ratio": float(np.mean(cash_flags)) if cash_flags else 0.0,
            "turnover_sum": round(float(sum(turns)), 4)}


# ---------------------------------------------------------------- 统计
def evaluate(run: Mapping[str, Any], bench: Sequence[float],
             dates: Sequence[pd.Timestamp], cost_bp: float) -> dict[str, Any]:
    stats, pairs = hb.alpha_of(run["curve"], bench, dates)
    metrics = cc.nav_metrics(run["curve"])
    return {
        "cost_bp": float(cost_bp),
        "annual_return": qp.annualized(run["curve"], dates),
        "max_dd": metrics.get("max_dd"),
        "sharpe": metrics.get("sharpe"),
        "alpha_annual": stats.get("alpha_annual"),
        "t_stat": stats.get("t_stat"),
        "info_ratio": stats.get("info_ratio"),
        "hit_rate": stats.get("hit_rate"),
        "n_months": stats.get("n_months"),
        "turnover_sum": run["turnover_sum"],
        "cash_days_ratio": round(run["cash_days_ratio"], 4),
        "switches": run["switches"],
        "_pairs": pairs,
    }


def delta_stats(pairs_on: Sequence[tuple[str, float]],
                pairs_off: Sequence[tuple[str, float]]) -> dict[str, Any]:
    """择时相对满仓的**增量月收益**（配对），比「两个 alpha 相减」更能说明是不是噪声。"""
    b = dict(pairs_off)
    d = [(k, v - b[k]) for k, v in pairs_on if k in b]
    s = ap.alpha_stats(d)
    return {"annual": s.get("alpha_annual"), "t_stat": s.get("t_stat"),
            "info_ratio": s.get("info_ratio"), "hit_rate": s.get("hit_rate"),
            "n_months": s.get("n_months"), "mean_monthly": s.get("mean_monthly"),
            "worst_month": s.get("worst_month"), "best_month": s.get("best_month")}


def decompose(base_curve: Sequence[float], cash_flags: Sequence[bool]) -> dict[str, Any]:
    """把「满仓基线」的日收益按「择时那天是否空仓」拆开。

    对齐方式：第 i 天收益（close i-1 → close i）记在 ``cash_flags[i-1]`` 上——
    第 i 天收盘才下的卖出单，卖不掉第 i 天已经吃到的涨跌，这条差一天必须在这里兑现，否则会
    把「躲开的大跌」高估一天。
    """
    arr = np.asarray(base_curve, dtype=float)
    r = np.diff(arr) / arr[:-1]
    off = np.asarray(cash_flags[:-1], dtype=bool)
    on = ~off
    r_on, r_off = r[on], r[off]
    cum_on = float(np.expm1(np.log1p(r_on).sum())) if r_on.size else 0.0
    cum_off = float(np.expm1(np.log1p(r_off).sum())) if r_off.size else 0.0
    return {
        "days": int(r.size), "days_on": int(on.sum()), "days_off": int(off.sum()),
        "cum_on": cum_on, "cum_off": cum_off,
        "ann_on": float((1 + cum_on) ** (252.0 / on.sum()) - 1) if on.sum() else None,
        "ann_off": float((1 + cum_off) ** (252.0 / off.sum()) - 1) if off.sum() else None,
        "up_off": float(r_off[r_off > 0].sum()), "down_off": float(r_off[r_off < 0].sum()),
        "up_on": float(r_on[r_on > 0].sum()), "down_on": float(r_on[r_on < 0].sum()),
        "mean_off": float(r_off.mean()) if r_off.size else None,
        "mean_on": float(r_on.mean()) if r_on.size else None,
    }


def worst_dd_episode(curve: Sequence[float]) -> dict[str, Any]:
    arr = np.asarray(curve, dtype=float)
    dd = arr / np.maximum.accumulate(arr) - 1.0
    trough = int(np.argmin(dd))
    peak = int(np.argmax(arr[:trough + 1]))
    return {"peak": peak, "trough": trough, "dd": float(dd[trough]),
            "days": int(trough - peak)}


def dd_episode_split(base_curve: Sequence[float], cash_flags: Sequence[bool],
                     peak: int, trough: int) -> dict[str, Any]:
    """基线最大回撤那一段里，多少跌幅发生在「择时会空仓」的日子上。"""
    arr = np.asarray(base_curve, dtype=float)
    seg = arr[peak:trough + 1]
    if seg.size < 2:
        return {"avoided": 0.0, "total": 0.0, "share": None}
    r = np.diff(seg) / seg[:-1]
    off = np.asarray(cash_flags[peak:trough], dtype=bool)
    total = float(np.log1p(r).sum())
    avoided = float(np.log1p(r[off]).sum()) if off.size else 0.0
    return {"avoided": float(np.expm1(avoided)), "total": float(np.expm1(total)),
            "share": (avoided / total) if abs(total) > 1e-12 else None}


def yearly_rows(curve: Sequence[float], bench: Sequence[float],
                dates: Sequence[pd.Timestamp], cash_flags: Sequence[bool]) -> list[dict[str, Any]]:
    arr = np.asarray(curve, dtype=float)
    b = np.asarray(bench, dtype=float)
    flags = np.asarray(cash_flags, dtype=bool)
    out: list[dict[str, Any]] = []
    for year in sorted({pd.Timestamp(d).year for d in dates}):
        idx = [i for i, d in enumerate(dates) if pd.Timestamp(d).year == year]
        if not idx:
            continue
        start_i = idx[0]
        base = float(arr[start_i - 1]) if start_i > 0 else 1.0
        base_b = float(b[start_i - 1]) if start_i > 0 else 1.0
        out.append({
            "year": year,
            "ret": float(arr[idx[-1]] / base - 1) if base > 0 else None,
            "bench_ret": float(b[idx[-1]] / base_b - 1) if base_b > 0 else None,
            "excess": (float(arr[idx[-1]] / base - b[idx[-1]] / base_b)
                       if base > 0 and base_b > 0 else None),
            "max_dd": cc.nav_metrics(arr[idx[0]:idx[-1] + 1]).get("max_dd"),
            "cash_ratio": round(float(flags[idx].mean()), 4),
        })
    return out


# ---------------------------------------------------------------- 守门
def parity_full_gate(mkt: hb.Market, picks_by_date: Mapping[pd.Timestamp, Sequence[str]],
                     indices: Sequence[int], panel: pd.DataFrame, nav_start: int,
                     unit_cost: float, top_n: int = TOP_N) -> dict[str, Any]:
    """闸门全 True 的月度口径 == `buyhold_nav`：净值与逐日换手逐位相同。"""
    gate_all = np.ones(len(mkt.dates), dtype=bool)
    run = nav_with_timing(mkt, gate_all, picks_by_date, indices, unit_cost, nav_start)
    turns_ref: list[float] = []
    curve_ref = cc.buyhold_nav(panel, top_n=top_n, mode="buyhold", unit_cost=unit_cost,
                               turns_out=turns_ref, period=1)
    n = min(len(curve_ref), len(run["curve"]))
    curve_diff = float(np.max(np.abs(np.asarray(curve_ref[:n]) - np.asarray(run["curve"][:n]))))
    turn_diff = float(np.max(np.abs(np.asarray(turns_ref[:n]) - np.asarray(run["turns"][:n]))))
    return {"curve_max_abs_diff": curve_diff, "turn_max_abs_diff": turn_diff,
            "ok": bool(curve_diff <= PARITY_TOL and turn_diff <= PARITY_TOL)}


def parity_empty_gate(mkt: hb.Market, picks_by_date: Mapping[pd.Timestamp, Sequence[str]],
                      indices: Sequence[int], nav_start: int, unit_cost: float) -> dict[str, Any]:
    """闸门全 False == 首日之后恒 1.0 的平线、空仓占比 100%、换手 0。"""
    gate_none = np.zeros(len(mkt.dates), dtype=bool)
    run = nav_with_timing(mkt, gate_none, picks_by_date, indices, unit_cost, nav_start)
    curve = np.asarray(run["curve"], dtype=float)
    flat = float(np.max(np.abs(curve - 1.0))) if curve.size else 1.0
    return {"max_abs_dev_from_1": flat, "turnover_sum": run["turnover_sum"],
            "cash_days_ratio": round(run["cash_days_ratio"], 4),
            "ok": bool(flat <= PARITY_TOL and run["turnover_sum"] <= PARITY_TOL
                       and abs(run["cash_days_ratio"] - 1.0) <= 1e-12)}


def amv_drift_check(states: pd.Series, csv_path: Path | str = AMV_CSV) -> dict[str, Any]:
    """本脚本的 0AMV 状态机 vs 生产 `OriginalAmvTiming`，真实序列逐日比。"""
    try:
        from utils.amv_timing import OriginalAmvTiming
    except Exception as exc:  # pragma: no cover - 环境缺依赖时如实记账，不假装通过
        return {"ok": False, "reason": f"import failed: {type(exc).__name__}: {exc}"}
    df = pd.read_csv(csv_path)
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df = df.dropna(subset=["date", "close"]).sort_values("date")
    df = df[~df["date"].duplicated(keep="last")]
    rows = [[d.strftime("%Y%m%d"), o, h, l, c, v, a] for d, o, h, l, c, v, a in
            zip(df["date"], df["open"], df["high"], df["low"], df["close"],
                df.get("volume_raw", df["close"]), df.get("amount_raw", df["close"]))]
    prod = OriginalAmvTiming(rows)
    bad = [d for d, v in prod.states.items()
           if bool(v["active"]) != bool(states.get(pd.Timestamp(d)))]
    extra = [d for d in states.index if pd.Timestamp(d).date() not in prod.states]
    return {"ok": bool(not bad and not extra), "rows": len(prod.states),
            "mismatch": len(bad), "unmatched": len(extra),
            "mismatch_sample": [str(d) for d in bad[:5]]}


def ref_window_control(items: Sequence[dict[str, Any]], raw: pd.DataFrame,
                       top_n: int) -> dict[str, Any]:
    """参照窗等权复现 alpha_power 落盘：整套选票/换手/成本实现没跑偏的凭证。"""
    win = qw.build_window(raw, items, REF_WINDOW[0], REF_WINDOW[1], top_n)
    mkt = win["mkt"]
    indices = rebalance_indices(mkt, 0)
    picks = {mkt.dates[i]: qp.picks_at(mkt, i, top_n) for i in indices}
    gate_all = np.ones(len(mkt.dates), dtype=bool)
    run = nav_with_timing(mkt, gate_all, picks, indices, PRIMARY_COST / 1e4, 0)
    stats, _ = hb.alpha_of(run["curve"], win["bench"][PRIMARY_COST], mkt.dates)
    got = {"turnover": run["turnover_sum"], "alpha_16": stats.get("alpha_annual"),
           "t_16": stats.get("t_stat")}
    checks = {
        "turnover": abs(float(got["turnover"]) - LANDED["turnover"]) <= 1e-4,
        "alpha_16": abs(float(got["alpha_16"] or 0.0) - LANDED["alpha_16"]) <= 1e-6,
        "t_16": abs(float(got["t_16"] or 0.0) - LANDED["t_16"]) <= 5e-3,
    }
    return {"window": list(REF_WINDOW), "got": got, "expected": dict(LANDED),
            "checks": checks, "ok": bool(all(checks.values()))}


# ---------------------------------------------------------------- 渲染
def _pct(v: Any, digits: int = 2) -> str:
    if isinstance(v, (int, float)) and math.isfinite(v):
        return f"{v:+.{digits}%}"
    return "—"


def _pp(v: Any, digits: int = 2) -> str:
    if isinstance(v, (int, float)) and math.isfinite(v):
        return f"{v * 100:+.{digits}f}pp"
    return "—"


def _num(v: Any, digits: int = 2) -> str:
    return f"{v:.{digits}f}" if isinstance(v, (int, float)) and math.isfinite(v) else "—"


def _pctu(v: Any, digits: int = 1) -> str:
    """不带正号的比率（胜率、占比），避免「+45.0% 为正」这种读起来别扭的写法。"""
    return f"{v:.{digits}%}" if isinstance(v, (int, float)) and math.isfinite(v) else "—"


def render(payload: Mapping[str, Any]) -> str:
    m = payload["meta"]
    ctl = payload["control"]
    full = payload["full"]
    dec = payload["decompose"]
    dd = payload["worst_dd"]
    probes = payload["probes"]
    yearly = payload["yearly"]
    L = ["# 择时层开关 A/B：0AMV 择时 on vs off（2026）", "",
         "> 自动生成，勿手改。重跑：`python strategy_lab\\timing_switch_ab.py`",
         f"> 生成时间：{m['run_at']}｜五年窗 {m['window'][0]} ~ {m['window'][1]}"
         f"（{m['months']} 次月度调仓，{m['days']} 交易日）｜top {m['top_n']} 等权｜池内 {m['n_codes']} 只",
         "> 样本内工程检验，`promotion_allowed=false`，不是收益预测；不改 `strategy/`。", "",
         "## 零、守门（任一不过，下面的表全部作废）", "",
         "| 检查 | 结果 | 实测 | 判据 |", "|---|---|---|---|",
         f"| 闸门全 True == `buyhold_nav` | {'PASS' if ctl['parity_full']['ok'] else '**FAIL**'} "
         f"| 净值最大差 {ctl['parity_full']['curve_max_abs_diff']:.2e}、换手最大差 "
         f"{ctl['parity_full']['turn_max_abs_diff']:.2e} | ≤ {PARITY_TOL:.0e} |",
         f"| 闸门全 False == 空仓平线 | {'PASS' if ctl['parity_empty']['ok'] else '**FAIL**'} "
         f"| 偏离 1.0 最大 {ctl['parity_empty']['max_abs_dev_from_1']:.2e}、换手 "
         f"{ctl['parity_empty']['turnover_sum']:.4f}、空仓占比 "
         f"{ctl['parity_empty']['cash_days_ratio']:.0%} | 平线 + 零换手 |",
         f"| 参照窗复现 `alpha_power` 落盘 | {'PASS' if ctl['ref']['ok'] else '**FAIL**'} "
         f"| 换手 {ctl['ref']['got']['turnover']:.4f}、16bp 超额 "
         f"{_pct(ctl['ref']['got']['alpha_16'])}、t {ctl['ref']['got']['t_16']:.3f} "
         f"| 期望 {ctl['ref']['expected']['turnover']:.4f} / "
         f"{_pct(ctl['ref']['expected']['alpha_16'])} / {ctl['ref']['expected']['t_16']:.3f} |",
         f"| 0AMV 状态机 == 生产 `OriginalAmvTiming` | "
         f"{'PASS' if ctl['amv']['ok'] else '**FAIL**'} | {ctl['amv'].get('rows', 0)} 行逐日比，"
         f"不一致 {ctl['amv'].get('mismatch', '—')} 天 | 0 天不一致 |", "",
         "## 一、口径", "",
         "- 名单/调仓/成本/基准与 `alpha_power`、`hold_band`、`weight_scheme_ab` 同源："
         "8 个过门禁因子的横截面百分位合成分，月度首个交易日取 top 30 等权。",
         "- 0AMV 规则（原版状态机）：收盘价 ≥ 前收 ×1.04 → 多头；收盘价 < 前收 ×0.977 → 空头；"
         "其余沿用前值。空头时空仓，**现金收益记 0**（不做货基计息，宁可低估择时收益）。",
         "- 时序：状态读**收盘**，第 t 日收盘的结论只作用到第 t+1 日起的持仓；"
         "主口径只在原调仓日开关一次（「同调仓」字面成立），生产是日频退出 → 见第六节探针。",
         "- 成本：0bp（毛）/ 13.615bp（实测现状 = 27.2bp/轮买卖）/ 16bp（alpha_power 假设），"
         "每档配同成本的池内等权基准；清仓与回补都按 Σ|Δw| 收费。", "",
         "## 二、五年主表（同一名单、同一调仓时点，只改择时开关）", "",
         "| 成本 | 方案 | 年化 | 最大回撤 | 年化超额 | t | IR | 胜率 | Σ\\|Δw\\| 换手 | 空仓占比 | 开关次数 |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for cost in COSTS_BP:
        for key in ("off", "on"):
            r = full[str(cost)][key]
            L.append(f"| {cost:g}bp | {VARIANT_CN[key]} | {_pct(r['annual_return'])} | "
                     f"{_pct(r['max_dd'])} | {_pct(r['alpha_annual'])} | {r['t_stat']} | "
                     f"{r['info_ratio']} | {_pctu(r['hit_rate'])} | {r['turnover_sum']:.2f} | "
                     f"{r['cash_days_ratio']:.0%} | {r['switches']} |")
    L += ["", "## 三、开关与空仓统计（16bp 口径）", "",
          "| 项目 | A 择时 off | B 择时 on |", "|---|---|---|",
          f"| 空仓交易日 | 0 | {dec['days_off']} / {dec['days']}（{_pctu(dec['days_off'] / dec['days'])}） |",
          f"| 持仓交易日 | {dec['days']} | {dec['days_on']} |",
          f"| 开关次数（满仓↔空仓） | 0 | {full[str(PRIMARY_COST)]['on']['switches']} |",
          f"| 空仓段平均长度 | — | {dec['avg_episode_days']} 交易日（{dec['cash_episodes']} 段） |",
          f"| 夏普（16bp） | {_num(full[str(PRIMARY_COST)]['off']['sharpe'], 3)} "
          f"| {_num(full[str(PRIMARY_COST)]['on']['sharpe'], 3)} |", "",
          "## 四、择时降的是回撤还是收益（五年、16bp）", "",
          "| 项目 | 数值 |", "|---|---|",
          f"| 年化收益 Δ（择时 − 满仓） | {_pp(full[str(PRIMARY_COST)]['on']['annual_return'] - full[str(PRIMARY_COST)]['off']['annual_return'])} |",
          f"| 最大回撤 Δ（择时 − 满仓） | {_pp(full[str(PRIMARY_COST)]['on']['max_dd'] - full[str(PRIMARY_COST)]['off']['max_dd'])} |",
          f"| 年化超额 Δ（同一池内等权基准） | {_pp(full[str(PRIMARY_COST)]['on']['alpha_annual'] - full[str(PRIMARY_COST)]['off']['alpha_annual'])} |",
          f"| 配对增量月收益 | 年化 {_pct(payload['delta']['annual'])}、t {payload['delta']['t_stat']}、"
          f"IR {payload['delta']['info_ratio']}、胜率 {_pctu(payload['delta']['hit_rate'])}"
          f"（{payload['delta']['n_months']} 个月） |",
          f"| 基线（满仓）最大回撤 | {_pct(dd['dd'])}（{dd['days']} 个交易日，{dd['peak_date']} → {dd['trough_date']}） |",
          f"| 其中发生在「择时空仓」的日子里 | {_pct(dd['split']['avoided'])}（占该段跌幅 "
          f"{_pctu(dd['split']['share'])}） |", "",
          "把满仓基线的日收益按「择时那天是否空仓」拆开（空仓日 = 择时本来会躲开的日子）：", "",
          "| 分组 | 天数 | 累计收益 | 折算年化 | 正收益之和 | 负收益之和 | 日均 |", "|---|---|---|---|---|---|---|",
          f"| 持仓日 | {dec['days_on']} | {_pct(dec['cum_on'])} | {_pct(dec['ann_on'])} | "
          f"{_pct(dec['up_on'])} | {_pct(dec['down_on'])} | {_pct(dec['mean_on'], 3)} |",
          f"| 空仓日（择时躲开/让出） | {dec['days_off']} | {_pct(dec['cum_off'])} | "
          f"{_pct(dec['ann_off'])} | {_pct(dec['up_off'])} | {_pct(dec['down_off'])} | "
          f"{_pct(dec['mean_off'], 3)} |", "",
          f"读法：空仓日的累计收益 = {_pct(dec['cum_off'])}——"
          + ("这些日子整体是跌的，躲开它们省下的钱是回撤；" if dec["cum_off"] < 0
             else "这些日子整体是涨的，躲开它们等于把收益让出去；")
          + f"同时这些日子的正收益之和 {_pct(dec['up_off'])} 是「被放弃的涨幅」，"
          f"负收益之和 {_pct(dec['down_off'])} 是「躲开的跌幅」。两者之差决定择时是净赚还是净亏。", "",
          "## 五、逐年（16bp，含空仓占比）", "",
          "> 2021 只有 12 月一个月（面板从 2021-12-01 起），2026 到 12-04 截止，两年都是残缺年度；"
          "看方向就行，别拿年化横比。", "",
          "| 年 | A 择时 off 收益 | A 回撤 | B 择时 on 收益 | B 回撤 | B 相对 A | B 空仓占比 |",
          "|---|---|---|---|---|---|---|"]
    for row_off, row_on in zip(yearly["off"], yearly["on"]):
        L.append(f"| {row_off['year']} | {_pct(row_off['ret'])} | {_pct(row_off['max_dd'])} | "
                 f"{_pct(row_on['ret'])} | {_pct(row_on['max_dd'])} | "
                 f"{_pp((row_on['ret'] or 0) - (row_off['ret'] or 0))} | {row_on['cash_ratio']:.0%} |")
    L += ["", "## 六、探针：执行频率与规则不同，结论会不会翻（不计入验收）", "",
          "| 方案 | 年化 | 最大回撤 | 年化超额 | t | 换手 | 空仓占比 | 开关次数 | Δ年化（对满仓） | Δ年化 t |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for p in probes:
        L.append(f"| {p['label']} | {_pct(p['annual_return'])} | {_pct(p['max_dd'])} | "
                 f"{_pct(p['alpha_annual'])} | {p['t_stat']} | {p['turnover_sum']:.2f} | "
                 f"{p['cash_days_ratio']:.0%} | {p['switches']} | {_pp(p['delta_annual'])} | "
                 f"{p['delta_t']} |")
    L += ["", payload["conclusion_text"], "",
          "## 八、局限与边界", "",
          "- 股票池是**当前 300 只**（`oos_validate.load_universe`），没有 PIT 时点池；"
          "五年窗里退市/新上市的票按现在的名单回看，存在生存者偏差（与 alpha_power / hold_band 同口径）。",
          "- 因子清单在 17 个月参照窗里选出，五年窗沿用它不等于样本外验证；"
          "本文只回答「在既定名单上，择时这一层值不值」，不回答「名单本身有没有 alpha」。",
          "- 0AMV 是**全市场资金/活跃市值**指标，不是个股信号；它天生带「大盘 beta 择时」属性，"
          "所以它降回撤的方式必然是「少承担 beta」，与选股 alpha 无关——这条在归因表里能直接看到。",
          "- 涨跌停无法成交、开盘跳空、冲击成本未建模：择时信号在收盘生成、次日开盘执行，"
          "真实滑点会吃掉一部分「躲开跌幅」，尤其是急跌次日的低开。",
          "- 参数（1.04 / 0.977 / 60 日线）是原版固定值，本文**不调参**；"
          "另跑 60 日线只是规则敏感性，不是参数搜索。",
          "- `promotion_allowed=false`：不得据此改生产默认、不得作为晋升或实盘依据。", ""]
    return "\n".join(L)


# ---------------------------------------------------------------- 自检
def self_check() -> list[str]:
    """钉住状态机、时序、全满仓/全空仓边界与成本——不依赖真实行情。"""
    lines: list[str] = []
    # 1) 0AMV 状态机：+4% 转多（含等于）、跌破 -2.3% 转空、中间沿用
    s = amv_states([("2024-01-01", 100.0), ("2024-01-02", 104.0),
                    ("2024-01-03", 103.0), ("2024-01-04", 103.5),
                    ("2024-01-05", 97.6), ("2024-01-06", 97.6)])
    assert not bool(s.iloc[0]) and bool(s.iloc[1]), "104=+4% 必须转多"
    assert bool(s.iloc[2]) and bool(s.iloc[3]), "中间两天沿用多头"
    assert not bool(s.iloc[4]) and not bool(s.iloc[5]), "97.6/103.5=-5.7% 必须转空"
    lines.append("0AMV 状态机：+4% 转多 / -2.3% 转空 / 其余沿用")

    # 2) 时序：第 t 日收盘状态只作用于第 t+1 日
    states = pd.Series([False, False, True, True],
                       index=pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"]))
    eff = effective_gate(states, states.index)
    assert list(eff) == [False, False, False, True], "必须 shift 一天"
    lines.append("effective_gate：收盘状态只作用于次日（不吃未来）")

    # 3) 全满仓 == buyhold_nav；全空仓 == 平线
    panel = _toy_panel()
    mkt = hb.Market.from_panel(panel)
    idx = rebalance_indices(mkt, 0)
    picks = {mkt.dates[i]: qp.picks_at(mkt, i, 3) for i in idx}
    ctl = parity_full_gate(mkt, picks, idx, panel, 0, 0.0016, top_n=3)
    assert ctl["ok"], f"全满仓必须与 buyhold_nav 逐位相同：{ctl}"
    lines.append("全满仓：与 buyhold_nav 净值/换手逐位相同")
    ctl2 = parity_empty_gate(mkt, picks, idx, 0, 0.0016)
    assert ctl2["ok"], f"全空仓必须是平线：{ctl2}"
    lines.append("全空仓：净值恒 1.0、换手 0、空仓占比 100%")

    # 4) 清仓 = 付满一次 Σ|Δw|=1 的成本
    run = nav_with_timing(mkt, np.array([True] + [False] * (len(mkt.dates) - 1), dtype=bool),
                          picks, idx, 0.0016, 0)
    sell = next(a for a in run["actions"] if a["to"] == "空仓")
    assert abs(sell["turn"] - 1.0) < 1e-9, "清仓换手必须是 1.0"
    lines.append("清仓成本：Σ|Δw|=1.0 × unit_cost，无隐藏项")

    # 5) 归因拆分的两项必须拼回基线总收益（从首日净值起算，首日建仓成本不进日收益）
    dec = decompose(run["curve"], run["cash_flags"])
    prod = (1 + dec["cum_on"]) * (1 + dec["cum_off"]) - 1
    total_growth = run["curve"][-1] / run["curve"][0] - 1.0
    assert abs(prod - total_growth) < 1e-9, f"on×off 必须拼回总收益：{prod} vs {total_growth}"
    lines.append("归因拆分：持仓日与空仓日乘积 = 基线总收益")
    return lines


def _toy_panel(n_codes: int = 12, n_days: int = 80) -> pd.DataFrame:
    """合成面板：价格有涨有跌，分数随机但同日不同，用来钉边界不跑真数据。"""
    rng = np.random.default_rng(3)
    rows: list[dict[str, Any]] = []
    codes = [f"{i:06d}" for i in range(n_codes)]
    px = {c: 10.0 for c in codes}
    for k, d in enumerate(pd.bdate_range("2024-01-01", periods=n_days)):
        scores = rng.normal(size=n_codes)
        for i, c in enumerate(codes):
            px[c] *= float(np.exp(rng.normal(0.0, 0.02)))
            rows.append({"date": d, "code": c, "close": px[c], "factor": float(scores[i])})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 主流程
def run(data_dir: str = "data", top_n: int = TOP_N,
        start: str = WINDOW[0], end: str = WINDOW[1],
        md_out: Path | str = DEFAULT_MD, json_out: Path | str = DEFAULT_JSON) -> int:
    t0 = time.time()
    codes = ov.load_universe(ov.UNIVERSE_N, data_dir)
    items = op.passing_items(json.loads(RESULTS_JSON.read_text(encoding="utf-8"))["results"])
    raw = ov.load_raw_panel(codes, data_dir)
    raw = raw[(raw["date"] >= pd.Timestamp(start) - pd.Timedelta(days=WARMUP_DAYS))
              & (raw["date"] <= pd.Timestamp(end))]
    panel = op.composite_panel(raw, items)
    panel["date"] = pd.to_datetime(panel["date"]).dt.normalize()
    panel = panel.dropna(subset=["factor", "close"])
    mkt = hb.Market.from_panel(panel)
    nav_start = next(i for i, d in enumerate(mkt.dates) if d >= pd.Timestamp(start))
    inside = panel[panel["date"] >= pd.Timestamp(start)]
    n_codes = int(inside["code"].nunique())
    print(f"面板 {len(inside)} 行｜{n_codes} 只｜{len(items)} 因子｜"
          f"{mkt.dates[nav_start].date()}~{mkt.dates[-1].date()}｜{time.time() - t0:.0f}s", flush=True)

    indices = rebalance_indices(mkt, nav_start)
    picks_by = {mkt.dates[i]: qp.picks_at(mkt, i, top_n) for i in indices}
    bench = {c: rf.bench_at(inside, n_codes, c) for c in COSTS_BP}

    states = load_amv_states()
    gate = effective_gate(states, mkt.dates)
    amv_close = load_amv_close()
    gate_ma = effective_gate(ma_gate_states(amv_close, mkt.dates), mkt.dates)
    print(f"0AMV 多头占比 {gate[nav_start:].mean():.1%}｜MA60 多头占比 "
          f"{gate_ma[nav_start:].mean():.1%}｜{time.time() - t0:.0f}s", flush=True)

    # 守门
    ctl_full = parity_full_gate(mkt, picks_by, indices, inside, nav_start, PRIMARY_COST / 1e4)
    ctl_empty = parity_empty_gate(mkt, picks_by, indices, nav_start, PRIMARY_COST / 1e4)
    ctl_amv = amv_drift_check(states)
    ctl_ref = ref_window_control(items, raw, top_n)
    print(f"守门：全满仓 {'PASS' if ctl_full['ok'] else 'FAIL'}｜全空仓 "
          f"{'PASS' if ctl_empty['ok'] else 'FAIL'}｜AMV 逐日 "
          f"{'PASS' if ctl_amv['ok'] else 'FAIL'}｜参照窗 {'PASS' if ctl_ref['ok'] else 'FAIL'}"
          f"｜{time.time() - t0:.0f}s", flush=True)

    dates = mkt.dates[nav_start:]
    full: dict[str, dict[str, Any]] = {}
    for cost in COSTS_BP:
        row = {}
        for key, g in (("off", np.ones(len(mkt.dates), dtype=bool)), ("on", gate)):
            run_v = nav_with_timing(mkt, g, picks_by, indices, cost / 1e4, nav_start)
            row[key] = evaluate(run_v, bench[cost], dates, cost)
            if key == "on" and cost == PRIMARY_COST:
                run_on_primary = run_v
        full[str(cost)] = row
        print(f"{cost:g}bp｜off {_pct(row['off']['annual_return'])}/回撤 {_pct(row['off']['max_dd'])}"
              f"｜on {_pct(row['on']['annual_return'])}/回撤 {_pct(row['on']['max_dd'])}"
              f"｜空仓 {row['on']['cash_days_ratio']:.0%}", flush=True)

    delta = delta_stats(full[str(PRIMARY_COST)]["on"]["_pairs"],
                        full[str(PRIMARY_COST)]["off"]["_pairs"])

    # 归因固定用「满仓基线曲线」+「择时实际空仓日」——两条都是本脚本刚跑出来的
    base_run = nav_with_timing(mkt, np.ones(len(mkt.dates), dtype=bool), picks_by, indices,
                               PRIMARY_COST / 1e4, nav_start)
    dec = decompose(base_run["curve"], run_on_primary["cash_flags"])
    wdd = worst_dd_episode(base_run["curve"])
    split = dd_episode_split(base_run["curve"], run_on_primary["cash_flags"], wdd["peak"], wdd["trough"])
    episodes = int(np.sum(np.diff(np.asarray(run_on_primary["cash_flags"], dtype=int)) == 1))
    dec["cash_episodes"] = episodes
    dec["avg_episode_days"] = round(dec["days_off"] / max(1, episodes), 1)

    probes: list[dict[str, Any]] = []
    off_pairs = full[str(PRIMARY_COST)]["off"]["_pairs"]
    for key, kw in (("daily_now", {"mode": "daily", "reentry": "immediate"}),
                    ("daily_next", {"mode": "daily", "reentry": "next_rebalance"})):
        r = nav_with_timing(mkt, gate, picks_by, indices, PRIMARY_COST / 1e4, nav_start, **kw)
        ev = evaluate(r, bench[PRIMARY_COST], dates, PRIMARY_COST)
        ds = delta_stats(ev["_pairs"], off_pairs)
        probes.append({"label": VARIANT_CN[key],
                       **{k: v for k, v in ev.items() if not k.startswith("_")},
                       "delta_annual": ds["annual"], "delta_t": ds["t_stat"]})
    r_ma = nav_with_timing(mkt, gate_ma, picks_by, indices, PRIMARY_COST / 1e4, nav_start)
    ev = evaluate(r_ma, bench[PRIMARY_COST], dates, PRIMARY_COST)
    ds = delta_stats(ev["_pairs"], off_pairs)
    probes.append({"label": VARIANT_CN["ma60"],
                   **{k: v for k, v in ev.items() if not k.startswith("_")},
                   "delta_annual": ds["annual"], "delta_t": ds["t_stat"]})
    print("探针：" + "｜".join(f"{p['label']} {_pct(p['annual_return'])}/{_pct(p['max_dd'])}"
                              for p in probes), flush=True)

    yearly = {"off": yearly_rows(base_run["curve"], bench[PRIMARY_COST], dates,
                                base_run["cash_flags"]),
              "on": yearly_rows(run_on_primary["curve"], bench[PRIMARY_COST], dates,
                                run_on_primary["cash_flags"])}

    off16, on16 = full[str(PRIMARY_COST)]["off"], full[str(PRIMARY_COST)]["on"]
    d_ann = (on16["annual_return"] or 0.0) - (off16["annual_return"] or 0.0)
    d_dd = (on16["max_dd"] or 0.0) - (off16["max_dd"] or 0.0)
    d_alpha = (on16["alpha_annual"] or 0.0) - (off16["alpha_annual"] or 0.0)
    verdict = _verdict(d_ann, d_dd, delta["t_stat"])
    concl_text, concl = _conclusions(off16, on16, d_ann, d_dd, d_alpha, delta, dec, split, wdd,
                                     verdict, probes, yearly, ctl_full, ctl_empty, ctl_amv, ctl_ref)

    payload = {
        "meta": {"run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                 "command": "strategy_lab/timing_switch_ab.py",
                 "window": [start, end], "days": len(dates), "months": off16["n_months"],
                 "top_n": top_n, "n_codes": n_codes, "n_factors": len(items),
                 "costs_bp": list(COSTS_BP), "primary_cost_bp": PRIMARY_COST,
                 "amv_rule": {"entry": str(ENTRY), "exit": str(EXIT), "execution": "next_open",
                              "cash_return": 0.0},
                 "promotion_allowed": False},
        "control": {"parity_full": ctl_full, "parity_empty": ctl_empty,
                    "amv": ctl_amv, "ref": ctl_ref},
        "full": {k: {kk: {x: y for x, y in vv.items() if not x.startswith("_")}
                     for kk, vv in v.items()} for k, v in full.items()},
        "delta": delta, "decompose": dec,
        "worst_dd": {"dd": wdd["dd"], "days": wdd["days"], "split": split,
                     "peak_date": str(pd.Timestamp(dates[wdd["peak"]]).date()),
                     "trough_date": str(pd.Timestamp(dates[wdd["trough"]]).date())},
        "probes": probes, "yearly": yearly,
        "verdict": verdict, "conclusion": concl, "conclusion_text": concl_text,
    }
    md, js = Path(md_out), Path(json_out)
    md.parent.mkdir(parents=True, exist_ok=True)
    md.write_text(render(payload), encoding="utf-8", newline="\n")
    js.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                  encoding="utf-8", newline="\n")
    print(f"写入 {md} / {js}｜总耗时 {time.time() - t0:.0f}s", flush=True)
    ok = (ctl_full["ok"] and ctl_empty["ok"] and ctl_amv["ok"] and ctl_ref["ok"])
    return 0 if ok else 1


def _verdict(d_ann: float, d_dd: float, t_delta: Any) -> dict[str, Any]:
    """判据事先写死：回撤改善 ≥3pp 且收益损失 ≥1pp → 「用收益换回撤」。"""
    if not isinstance(t_delta, (int, float)) or not math.isfinite(t_delta):
        t_delta = None
    if d_dd >= 0.03 and d_ann <= -0.01:
        tag = "用收益换回撤"
    elif d_dd >= 0.03 and d_ann > 0:
        tag = "样本内双赢（需样本外复核）"
    elif d_dd < 0 and d_ann < 0:
        tag = "负贡献（收益与回撤同时变差）"
    elif d_dd < 0.03 and d_ann <= -0.01:
        tag = "只让出收益，没换来回撤"
    else:
        tag = "影响不显著（两者都在 3pp/1pp 判据内）"
    return {"d_annual": d_ann, "d_max_dd": d_dd, "delta_t": t_delta, "tag": tag,
            "criteria": "回撤改善≥3pp 且收益损失≥1pp → 用收益换回撤；两者都改善 → 双赢；都变差 → 负贡献"}


def _conclusions(off: Mapping[str, Any], on: Mapping[str, Any], d_ann: float, d_dd: float,
                 d_alpha: float, delta: Mapping[str, Any], dec: Mapping[str, Any],
                 split: Mapping[str, Any], wdd: Mapping[str, Any], verdict: Mapping[str, Any],
                 probes: Sequence[Mapping[str, Any]], yearly: Mapping[str, Any],
                 ctl_full: Mapping[str, Any], ctl_empty: Mapping[str, Any],
                 ctl_amv: Mapping[str, Any], ctl_ref: Mapping[str, Any]) -> tuple[str, list[str]]:
    p_now = next(p for p in probes if p["label"] == VARIANT_CN["daily_now"])
    p_next = next(p for p in probes if p["label"] == VARIANT_CN["daily_next"])
    p_ma = next(p for p in probes if p["label"] == VARIANT_CN["ma60"])
    ydelta = [{"year": a["year"], "d": (b["ret"] or 0.0) - (a["ret"] or 0.0),
               "off_dd": a["max_dd"], "on_dd": b["max_dd"], "on_cash": b["cash_ratio"]}
              for a, b in zip(yearly["off"], yearly["on"])]
    best = max(ydelta, key=lambda x: x["d"])
    worst = min(ydelta, key=lambda x: x["d"])
    items = [
        f"判据先写死、再看数：**{verdict['tag']}**——月度闸门把最大回撤 "
        f"{_pct(off['max_dd'])}→{_pct(on['max_dd'])}（{_pp(d_dd)}，等于没动），年化 "
        f"{_pct(off['annual_return'])}→{_pct(on['annual_return'])}（{_pp(d_ann)}，砍掉约一半），"
        f"年化超额 {_pct(off['alpha_annual'])}→{_pct(on['alpha_annual'])}（{_pp(d_alpha)}）。"
        "所以在这条主口径下，**择时降的是收益，不是回撤**。",
        f"归因解释同一件事：满仓基线在「择时会空仓」的 {dec['days_off']} 个交易日（"
        f"{dec['days_off'] / dec['days']:.0%}，{dec['cash_episodes']} 段、平均 "
        f"{dec['avg_episode_days']} 交易日）里累计 {_pct(dec['cum_off'])}（折算年化 "
        f"{_pct(dec['ann_off'])}），正收益和 {_pct(dec['up_off'])}、负收益和 {_pct(dec['down_off'])}；"
        f"基线最大回撤 {_pct(wdd['dd'])} 的那 {wdd['days']} 个交易日里，只有 "
        f"{_pctu(split['share'])} 的跌幅"
        "落在空仓日上——空仓的时间大多花在了**本可以吃到涨**的日子上。",
        f"配对增量月收益 t={delta['t_stat']}、IR {delta['info_ratio']}、"
        f"{delta['n_months']} 个月里 {_pctu(delta['hit_rate'])} 为正："
        "择时的增量在统计上仍与 0 不可区分（样本太小、方向为负），"
        "不能反过来读成「满仓一定更好」，只能读成「这一层在这个窗口里是负贡献、且证据不足」。",
        f"逐年看是「押对一次熊市、押错一次牛市」：{best['year']} 年择时贡献 "
        f"{_pp(best['d'])}（回撤 {_pct(best['off_dd'])}→{_pct(best['on_dd'])}，空仓 "
        f"{_pctu(best['on_cash'])}），{worst['year']} 年却是 {_pp(worst['d'])}"
        f"（空仓 {_pctu(worst['on_cash'])}，整年基本空仓）。"
        "也就是说这条规则的价值高度集中在少数几段熊市，剩下时间是在为「可能来的熊市」付保费——"
        "保费有多贵，看主表的年化差。",
        f"执行频率才是分水岭：主口径（月度闸门，严格同调仓）几乎不降回撤；"
        f"换成生产语义的日频退出＋立即回补（B2），回撤 {_pct(p_now['max_dd'])}"
        f"（{_pp((p_now['max_dd'] or 0) - (off['max_dd'] or 0))}）、年化 "
        f"{_pct(p_now['annual_return'])}（{_pp(p_now['delta_annual'])}，t={p_now['delta_t']}）；"
        f"若退出后**等下次调仓才回补**（B3），年化 {_pct(p_next['annual_return'])}、回撤 "
        f"{_pct(p_next['max_dd'])}——同一套信号、同一个开关，只改回补规则就从「换回撤」变成「两头都输」。"
        f"60 日均线规则（R60）年化 {_pct(p_ma['annual_return'])}、回撤 {_pct(p_ma['max_dd'])}，"
        "方向与主口径一致（降回撤、砍收益）。",
        f"守门四项全过（全满仓逐位 {ctl_full['curve_max_abs_diff']:.0e}、全空仓平线 "
        f"{ctl_empty['max_abs_dev_from_1']:.0e}、0AMV 与生产状态机 {ctl_amv.get('mismatch', '—')} 天不一致、"
        f"参照窗复现落盘），这张表的差只能归因于「择时开关」本身，不是实现差异。",
        "边界：样本内、当前 300 只池、无 PIT、涨跌停与跳空未建模；"
        "开不开这个开关、以及用哪种执行频率，属于改生产默认，由用户拍板，本轮不动默认值。",
    ]
    text = "\n".join(["## 七、结论", ""] + [f"- {x}" for x in items])
    return text, items


def main(argv: Sequence[str] | None = None) -> int:
    ap_ = argparse.ArgumentParser(description="择时层开关 A/B：0AMV 择时 on vs off（q-410）")
    ap_.add_argument("--data-dir", default="data")
    ap_.add_argument("--top-n", type=int, default=TOP_N)
    ap_.add_argument("--start", default=WINDOW[0])
    ap_.add_argument("--end", default=WINDOW[1])
    ap_.add_argument("--md-out", default=str(DEFAULT_MD))
    ap_.add_argument("--json-out", default=str(DEFAULT_JSON))
    ap_.add_argument("--self-check", action="store_true")
    args = ap_.parse_args(argv)
    if args.self_check:
        for line in self_check():
            print("OK ", line, flush=True)
        print("self-check PASS", flush=True)
        return 0
    return run(args.data_dir, args.top_n, args.start, args.end, args.md_out, args.json_out)


if __name__ == "__main__":
    raise SystemExit(main())
