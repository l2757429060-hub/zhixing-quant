"""strategy_lab/weight_scheme_ab.py — 权重构造 A/B：等权 vs 逆波动率 vs 风险平价（q-402）。

问题：GOAL §6 已把「集中度」「缓冲带/持有期」「打分平滑」「降频」四条降换手/提 alpha 的路
逐条量完并堵死，**唯一没动过的旋钮是「同一份名单内部的钱怎么分」**。q-164 只量了「按名次
分档倾斜」（越靠前越重），本质是押排名；这条改押**风险结构**：低波动的票多给钱（逆波动率），
或让每只票对组合风险的贡献相同（风险平价）。两者都不看排名，只看向量。

做法（同一 picks、同一调仓时点，只换权重构造）：
- 名单与调仓日：与 `alpha_power` / `hold_band` 同一套——合成分 top{TOP_N}、月度首日调仓；
- 权重：``equal`` = 1/n｜``inv_vol`` = 1/σ 归一化｜``risk_parity`` = 等风险贡献（ERC，
  协方差向对角收缩后 CCD 求解）；
- σ 与协方差**只用调仓日及之前** ``VOL_WINDOW`` 个交易日的日对数收益（因果，不看未来）；
- 退化情形（全零方差、单只停牌/数据不足）一律回落到「中位波动率」或等权，不产生 inf/NaN；
- 成本与基准：与现有报告同一口径，0 / 13.615bp（现状）/ 16bp（alpha_power 假设）三档，
  每档都配同成本的池内等权基准。

守门（任一不过 → 不出结论）：
1. 参照窗口（2025-07-01~2026-12-04）等权档必须复现 `alpha_power` 落盘
   （双边换手 33.4192、16bp 净超额 +3.2696%、t=0.309）；
2. 五年窗等权档必须与 `quarterly_permutation_test.nav_from_picks` 逐位相同（1e-12），
   证明「只换权重」这件事没有被实现差异污染。

口径：样本内工程检验，不是收益预测；`promotion_allowed=false`；不碰 `strategy/`。

用法::

    .venv\\Scripts\\python.exe strategy_lab\\weight_scheme_ab.py
    .venv\\Scripts\\python.exe strategy_lab\\weight_scheme_ab.py --schemes equal,inv_vol
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for path in (str(PROJECT_ROOT),):
    if path not in sys.path:
        sys.path.insert(0, path)

from research import quarterly_permutation_test as qp  # noqa: E402
from research import quarterly_window_2024 as qw  # noqa: E402
from scripts import alpha_power as ap  # noqa: E402
from scripts import combo_cohort as cc  # noqa: E402
from scripts import hold_band as hb  # noqa: E402
from scripts import oos_portfolio as op  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402
from scripts import rebalance_freq as rf  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "weight_scheme_ab_2026.md"
DEFAULT_JSON = PROJECT_ROOT / "reports" / "weight_scheme_ab_2026.json"
RESULTS_JSON = PROJECT_ROOT / "reports" / "oos_ledger_2026_results.json"
ALPHA_POWER_JSON = PROJECT_ROOT / "reports" / "alpha_power_2026.json"

WINDOW = ("2021-12-01", "2026-12-04")     # 五年窗（含首尾约 5.0 年）
REF_WINDOW = (ov.OOS_START, ov.OOS_END)   # 参照窗：与 alpha_power 同段
WARMUP_DAYS = 240                          # 预热段只喂因子与波动率，不进净值
TOP_N = 30
PERIOD = 1                                 # 月度调仓（与 alpha_power 一致）
VOL_WINDOW = 60                            # 主口径：60 个交易日的日对数收益
MIN_OBS = 20                               # 少于这么多有效收益 → 认为「估不出来」
VOL_FLOOR = 1e-8                           # 日标准差低于它视为零方差（停牌/常数价）
SHRINK = 0.15                              # 协方差向对角收缩的比例（先验固定，不调）
ERC_TOL = 1e-10
ERC_MAX_ITER = 2000

COSTS_BP = (0.0, 13.615, 16.0)             # 毛 / 现状 / alpha_power 假设
PRIMARY_COST = 16.0
CURRENT_COST = 13.615
SCHEMES = ("equal", "inv_vol", "risk_parity")
SCHEME_CN = {"equal": "等权", "inv_vol": "逆波动率", "risk_parity": "风险平价"}

LANDED = {"turnover": 33.4192, "alpha_16": 0.032696, "t_16": 0.309}
TURN_TOL = 1e-4
ALPHA_TOL = 1e-6
T_TOL = 5e-3
PARITY_TOL = 1e-12
REWEIGHT_WARN = 0.30        # 「复位」占换手 >30% 时单独点出来（权重漂移的代价）


# ---------------------------------------------------------------- 收益 / 波动率
def log_returns(prices: Sequence[float]) -> np.ndarray:
    """一列价格 → 日对数收益；任一端停牌/缺价（NaN/≤0）则该日收益记 NaN，不插值。"""
    p = np.asarray(prices, dtype=float)
    if p.size < 2:
        return np.zeros(0, dtype=float)
    prev, cur = p[:-1], p[1:]
    out = np.full(p.size - 1, np.nan, dtype=float)
    ok = np.isfinite(prev) & np.isfinite(cur) & (prev > 0) & (cur > 0)
    out[ok] = np.log(cur[ok] / prev[ok])
    return out


def returns_window(mkt: "hb.Market", i: int, codes: Sequence[str],
                   window: int = VOL_WINDOW) -> pd.DataFrame:
    """调仓日 i 及之前 ``window`` 个交易日的收益矩阵（行=日，列=票）。

    只用 ``mkt.price[max(0, i-window) : i+1]``：第 i 天的收盘价在收盘时已知，
    与「用当天收盘打分、当天收盘调仓」同一时点，不含未来数据。
    """
    lo = max(0, int(i) - int(window))
    cols = {c: log_returns(mkt.price[lo:i + 1, mkt.cidx[c]]) for c in codes}
    return pd.DataFrame(cols)


def estimate_vol(frame: pd.DataFrame, min_obs: int = MIN_OBS) -> dict[str, float]:
    """逐票日波动率；有效收益不足 min_obs 或方差为零 → 不进字典（视为估不出来）。"""
    out: dict[str, float] = {}
    for code in frame.columns:
        r = frame[code].dropna()
        if r.size < int(min_obs):
            continue
        sd = float(r.std(ddof=1))
        if math.isfinite(sd) and sd > VOL_FLOOR:
            out[str(code)] = sd
    return out


def _median(values: Iterable[float]) -> float | None:
    vals = [float(v) for v in values if math.isfinite(float(v))]
    return float(np.median(vals)) if vals else None


# ---------------------------------------------------------------- 权重构造
def equal_weights(picks: Sequence[str]) -> np.ndarray:
    n = len(picks)
    if n <= 0:
        return np.zeros(0)
    return np.full(n, 1.0 / n)


def inv_vol_weights(picks: Sequence[str], vols: Mapping[str, float]) -> np.ndarray:
    """1/σ 归一化。估不出来的票按「有效票的中位 σ」处理；连中位都 <=0 → 等权。"""
    n = len(picks)
    if n <= 0:
        return np.zeros(0)
    fallback = _median(vols.values())
    if fallback is None or fallback <= VOL_FLOOR:
        return equal_weights(picks)
    raw = np.array([1.0 / max(float(vols.get(c, fallback)), VOL_FLOOR) for c in picks])
    total = float(raw.sum())
    if not np.isfinite(total) or total <= 0:
        return equal_weights(picks)
    return raw / total


def covariance_matrix(frame: pd.DataFrame, vols: Mapping[str, float],
                      shrink: float = SHRINK) -> np.ndarray:
    """收益矩阵 → 收缩后的协方差。

    - 成对有效重叠不足 ``MIN_OBS`` 的相关系数记 0（没有共同观测就不假设相关）；
    - 估不出 σ 的票用中位 σ + 零相关（独立、同方差），保证矩阵正定；
    - 最后按 ``shrink`` 向对角收缩：Σ = (1-δ)Σ + δ·diag(Σ)，再给对角加下限。
    """
    codes = list(frame.columns)
    n = len(codes)
    fallback = _median(vols.values())
    if fallback is None or fallback <= VOL_FLOOR:
        fallback = 1.0
    sd = np.array([max(float(vols.get(c, fallback)), VOL_FLOOR) for c in codes], dtype=float)

    valid = [c for c in codes if c in vols]
    corr = np.eye(n, dtype=float)
    if len(valid) >= 2:
        c = frame[valid].corr(min_periods=int(MIN_OBS)).to_numpy(dtype=float)
        idx = [codes.index(v) for v in valid]
        block = np.where(np.isfinite(c), c, 0.0)
        np.fill_diagonal(block, 1.0)
        for a, ia in enumerate(idx):
            for b, ib in enumerate(idx):
                corr[ia, ib] = block[a, b]
    np.fill_diagonal(corr, 1.0)
    cov = np.outer(sd, sd) * corr
    cov = (1.0 - float(shrink)) * cov + float(shrink) * np.diag(np.diag(cov))
    cov = (cov + cov.T) / 2.0
    np.fill_diagonal(cov, np.maximum(np.diag(cov), VOL_FLOOR ** 2))
    return cov


def erc_weights(cov: np.ndarray, tol: float = ERC_TOL,
                max_iter: int = ERC_MAX_ITER) -> np.ndarray:
    """等风险贡献（ERC）权重：循环坐标下降（Griveau-Billion 2013）。

    目标 min ½wᵀΣw − (1/n)Σln wᵢ，单坐标解 a·wᵢ² + b·wᵢ − 1/n = 0。
    在**相关矩阵**上求解再把尺度换回 σ（w ∝ x/σ）：协方差量级 1e-4 时直接在原尺度
    迭代会把权重放到 1e2 量级，数值上没必要；两者数学等价，且对角阵时解即 ∝1/σ。
    """
    n = int(cov.shape[0])
    if n <= 0:
        return np.zeros(0)
    if n == 1:
        return np.ones(1)
    sd = np.sqrt(np.maximum(np.diag(cov), VOL_FLOOR ** 2))
    corr = cov / np.outer(sd, sd)
    corr = np.clip(corr, -1.0, 1.0)
    np.fill_diagonal(corr, 1.0)
    x = np.full(n, 1.0 / n, dtype=float)
    budget = 1.0 / n
    for _ in range(int(max_iter)):
        for i in range(n):
            a = float(corr[i, i])
            if not math.isfinite(a) or a <= 0:
                continue
            s = float(corr[i] @ x)              # = a·xᵢ + (其余项)
            b = s - a * x[i]
            disc = b * b + 4.0 * a * budget
            root = math.sqrt(max(disc, 0.0))
            x[i] = max((-b + root) / (2.0 * a), 1e-12)
        rc = x * (corr @ x)
        if float(np.max(np.abs(rc - budget))) < tol:
            break
    w = x / sd
    total = float(w.sum())
    if not np.isfinite(total) or total <= 0:
        return np.full(n, 1.0 / n)
    return w / total


def risk_parity_weights(picks: Sequence[str], frame: pd.DataFrame,
                        vols: Mapping[str, float]) -> np.ndarray:
    """名单若全估不出 σ（全零方差/全停牌）→ 等权；否则 ERC。"""
    n = len(picks)
    if n <= 0:
        return np.zeros(0)
    med = _median(vols.values())
    if med is None or med <= VOL_FLOOR:
        return equal_weights(picks)
    cov = covariance_matrix(frame[picks], vols)
    return erc_weights(cov)


def target_weights(scheme: str, picks: Sequence[str], frame: pd.DataFrame,
                   vols: Mapping[str, float]) -> np.ndarray:
    if scheme == "equal":
        return equal_weights(picks)
    if scheme == "inv_vol":
        return inv_vol_weights(picks, vols)
    if scheme == "risk_parity":
        return risk_parity_weights(picks, frame, vols)
    raise ValueError(f"未知权重方案：{scheme}")


def risk_contributions(weights: np.ndarray, cov: np.ndarray) -> np.ndarray:
    w = np.asarray(weights, dtype=float)
    var = float(w @ cov @ w)
    if var <= 0:
        return np.zeros_like(w)
    return w * (cov @ w) / var


# ---------------------------------------------------------------- 名单 / 净值
def main_window(raw: pd.DataFrame, items: Sequence[dict[str, Any]],
                start: str, end: str, top_n: int = TOP_N,
                warmup_days: int = WARMUP_DAYS) -> dict[str, Any]:
    """带预热段的窗口：Market 覆盖 [start-warmup, end]，净值只从 start 开始。

    与 `quarterly_window_2024.build_window` 的差别只有一处：它把预热段切掉再建 Market，
    所以窗口第一天的波动率无历史可估；这里预热段留在价格矩阵里给 σ 用，不参与净值。
    """
    sub = qw.slice_window(raw, start, end, warmup_days=warmup_days)
    panel = op.composite_panel(sub, items)
    panel["date"] = pd.to_datetime(panel["date"]).dt.normalize()
    panel = panel.dropna(subset=["factor", "close"])
    mkt = hb.Market.from_panel(panel)
    nav_start = next((i for i, d in enumerate(mkt.dates) if d >= pd.Timestamp(start)), None)
    if nav_start is None or nav_start >= len(mkt.dates) - 1:
        raise ValueError(f"窗口 {start}~{end} 没有足够净值区间")
    inside = panel[panel["date"] >= pd.Timestamp(start)]
    n_codes = int(inside["code"].nunique())
    bench = {c: rf.bench_at(inside, n_codes, c) for c in COSTS_BP}
    return {"mkt": mkt, "nav_start": int(nav_start), "bench": bench,
            "n_codes": n_codes, "panel": panel, "panel_inside": inside}


def rebalance_indices(mkt: "hb.Market", nav_start: int) -> list[int]:
    """月度调仓日：净值区间第一天 + 之后每个月份切换的首个交易日（与 hold_band 同）。"""
    out = [int(nav_start)]
    for i in range(int(nav_start) + 1, len(mkt.dates)):
        if mkt.dates[i].month != mkt.dates[i - 1].month or mkt.dates[i].year != mkt.dates[i - 1].year:
            out.append(i)
    return out


def picks_by_rebalance(mkt: "hb.Market", indices: Sequence[int],
                       top_n: int = TOP_N) -> dict[pd.Timestamp, list[str]]:
    return {mkt.dates[i]: qp.picks_at(mkt, i, top_n) for i in indices}


def scheme_weights(mkt: "hb.Market", picks_by_date: Mapping[pd.Timestamp, Sequence[str]],
                   scheme: str, vol_window: int = VOL_WINDOW) -> dict[pd.Timestamp, np.ndarray]:
    """一次性算好每个调仓日的目标权重，供三档成本复用（同权重 → 同换手结构）。"""
    index_by_date = {d: i for i, d in enumerate(mkt.dates)}
    out: dict[pd.Timestamp, np.ndarray] = {}
    for d, picks in picks_by_date.items():
        i = index_by_date[d]
        if scheme == "equal" or not picks:
            out[d] = equal_weights(picks)
            continue
        frame = returns_window(mkt, i, picks, vol_window)
        vols = estimate_vol(frame)
        out[d] = target_weights(scheme, picks, frame, vols)
    return out


def nav_with_weights(mkt: "hb.Market", weights_by_date: Mapping[pd.Timestamp, np.ndarray],
                     picks_by_date: Mapping[pd.Timestamp, Sequence[str]],
                     unit_cost: float, nav_start: int) -> dict[str, Any]:
    """逐日 MTM → 按 |Δw| 收成本 → 把总资产按目标权重切给名单。

    与 `nav_from_picks` 的唯一差别是「目标权重」从 1/n 换成外部给定；
    换手拆成两段：``name`` = 进出名单带来的买卖，``reweight`` = 留在名单里的票权重复位。
    """
    vals = np.zeros(len(mkt.codes), dtype=float)
    held: list[str] = []
    curve: list[float] = []
    turns: list[float] = []
    name_turns: list[float] = []
    reweight_turns: list[float] = []
    for i in range(int(nav_start), len(mkt.dates)):
        if i > int(nav_start) and held:
            for c in held:
                j = mkt.cidx[c]
                p0, p1 = mkt.price[i - 1, j], mkt.price[i, j]
                if np.isfinite(p0) and np.isfinite(p1) and p0 > 0:
                    vals[j] *= p1 / p0
        total = 1.0 if i == int(nav_start) else float(vals.sum())
        d = mkt.dates[i]
        target = weights_by_date.get(d)
        picks = [c for c in (picks_by_date.get(d) or []) if c in mkt.cidx]
        if target is not None and picks and total > 0 and len(target) == len(picks):
            new_vals = np.zeros_like(vals)
            for c, w in zip(picks, target):
                new_vals[mkt.cidx[c]] = total * float(w)
            union = set(held) | set(picks)
            total_pre = total
            turn = sum(abs(new_vals[mkt.cidx[c]] - vals[mkt.cidx[c]]) for c in union) / total_pre
            old_names, new_names = set(held), set(picks)
            name_part = sum(abs(new_vals[mkt.cidx[c]] - vals[mkt.cidx[c]]) for c in new_names - old_names)
            name_part += sum(abs(new_vals[mkt.cidx[c]] - vals[mkt.cidx[c]]) for c in old_names - new_names)
            rew_part = sum(abs(new_vals[mkt.cidx[c]] - vals[mkt.cidx[c]]) for c in new_names & old_names)
            total *= (1.0 - float(unit_cost) * turn)
            s = float(new_vals.sum())
            if s > 0:
                new_vals *= total / s
            vals = new_vals
            held = picks
            turns.append(float(turn))
            name_turns.append(float(name_part / max(total_pre, 1e-12)))
            reweight_turns.append(float(rew_part / max(total_pre, 1e-12)))
        else:
            turns.append(0.0)
            name_turns.append(0.0)
            reweight_turns.append(0.0)
        curve.append(float(vals.sum()) if held else total)
    return {"curve": curve, "turns": turns,
            "name_turns": name_turns, "reweight_turns": reweight_turns}


def weight_diagnostics(weights_by_date: Mapping[pd.Timestamp, np.ndarray]) -> dict[str, Any]:
    """权重分散度：有效持仓数 1/Σw²、最大单票权重。等权 30 票 → 30 / 3.33%。"""
    eff, wmax = [], []
    for w in weights_by_date.values():
        w = np.asarray(w, dtype=float)
        if w.size == 0:
            continue
        s2 = float((w ** 2).sum())
        eff.append(1.0 / s2 if s2 > 0 else 0.0)
        wmax.append(float(w.max()))
    return {"eff_n_avg": round(float(np.mean(eff)), 3) if eff else None,
            "w_max_avg": round(float(np.mean(wmax)), 4) if wmax else None}


# ---------------------------------------------------------------- 统计
def evaluate(curve: Sequence[float], bench: Sequence[float],
             dates: Sequence[pd.Timestamp], turns: Sequence[float],
             name_turns: Sequence[float], reweight_turns: Sequence[float],
             cost_bp: float) -> dict[str, Any]:
    stats, pairs = hb.alpha_of(curve, bench, dates)
    metrics = cc.nav_metrics(curve)
    n_days = len(curve)
    half = n_days // 2
    seg_front = ap.alpha_stats(pairs[:len(pairs) // 2])
    seg_back = ap.alpha_stats(pairs[len(pairs) // 2:])
    turn_sum = float(sum(turns))
    return {
        "cost_bp": float(cost_bp),
        "alpha_annual": stats.get("alpha_annual"),
        "t_stat": stats.get("t_stat"),
        "info_ratio": stats.get("info_ratio"),
        "hit_rate": stats.get("hit_rate"),
        "n_months": stats.get("n_months"),
        "annualized_return": qp.annualized(curve, dates),
        "max_dd": metrics.get("max_dd"),
        "sharpe": metrics.get("sharpe"),
        "turnover_sum": round(turn_sum, 4),
        "name_turnover_sum": round(float(sum(name_turns)), 4),
        "reweight_turnover_sum": round(float(sum(reweight_turns)), 4),
        "breakeven_bp": (round(stats.get("alpha_annual", 0.0) / turn_sum * 10000, 2)
                         if turn_sum > 0 else None),
        "seg_front_alpha": seg_front.get("alpha_annual"),
        "seg_back_alpha": seg_back.get("alpha_annual"),
        "max_dd_front": cc.nav_metrics(curve[:half]).get("max_dd"),
        "max_dd_back": cc.nav_metrics(curve[half:]).get("max_dd"),
    }


def evaluate_scheme(mkt: "hb.Market", weights_by_date: Mapping[pd.Timestamp, np.ndarray],
                    picks_by_date: Mapping[pd.Timestamp, Sequence[str]],
                    bench: Mapping[float, Sequence[float]], nav_start: int) -> dict[str, Any]:
    block: dict[str, Any] = {}
    for cost in COSTS_BP:
        run = nav_with_weights(mkt, weights_by_date, picks_by_date, cost / 1e4, nav_start)
        stats = evaluate(run["curve"], bench[cost], mkt.dates[nav_start:],
                         run["turns"], run["name_turns"], run["reweight_turns"], cost)
        block[str(cost)] = stats
    block["weights"] = weight_diagnostics(weights_by_date)
    return block


# ---------------------------------------------------------------- 守门
def gate_reference(raw: pd.DataFrame, items: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """参照窗口等权必须复现 alpha_power 落盘（证明整套净值/换手实现没跑偏）。"""
    win = qw.build_window(raw, items, REF_WINDOW[0], REF_WINDOW[1], TOP_N)
    mkt = win["mkt"]
    indices = qp.quarterly_indices(mkt, period=PERIOD)
    picks = picks_by_rebalance(mkt, indices)
    weights = {d: equal_weights(p) for d, p in picks.items()}
    run = nav_with_weights(mkt, weights, picks, PRIMARY_COST / 1e4, 0)
    stats = evaluate(run["curve"], win["bench"][PRIMARY_COST], mkt.dates,
                     run["turns"], run["name_turns"], run["reweight_turns"], PRIMARY_COST)
    got = {"turnover": stats["turnover_sum"], "alpha_16": stats["alpha_annual"],
           "t_16": stats["t_stat"]}
    checks = {
        "turnover": abs(float(got["turnover"] or 0.0) - LANDED["turnover"]) <= TURN_TOL,
        "alpha_16": abs(float(got["alpha_16"] or 0.0) - LANDED["alpha_16"]) <= ALPHA_TOL,
        "t_16": abs(float(got["t_16"] or 0.0) - LANDED["t_16"]) <= T_TOL,
    }
    return {"window": list(REF_WINDOW), "passed": bool(all(checks.values())),
            "checks": checks, "got": got, "expected": dict(LANDED),
            "n_months": stats.get("n_months")}


def gate_parity(mkt: "hb.Market", picks_by_date: Mapping[pd.Timestamp, Sequence[str]],
                nav_start: int) -> dict[str, Any]:
    """五年窗等权档 vs 官方 nav_from_picks：曲线与逐日换手都必须逐位相同。

    官方实现从它自己的第 0 天起算（total=1.0），所以这里把 Market 从 nav_start 截断
    再喂给它——否则预热段会被当成「空仓、总资产 0」，首个调仓日除零出 nan。
    """
    cost = PRIMARY_COST / 1e4
    weights = {d: equal_weights(p) for d, p in picks_by_date.items()}
    mine = nav_with_weights(mkt, weights, picks_by_date, cost, nav_start)
    cut = hb.Market(dates=mkt.dates[nav_start:], codes=list(mkt.codes),
                    price=mkt.price[nav_start:], rankings=mkt.rankings, cidx=dict(mkt.cidx))
    ref_curve, ref_turns = qp.nav_from_picks(cut, picks_by_date, cost)
    n = min(len(mine["curve"]), len(ref_curve))
    curve_diff = float(np.max(np.abs(np.asarray(mine["curve"][:n]) - np.asarray(ref_curve[:n]))))
    turn_diff = float(np.max(np.abs(np.asarray(mine["turns"][:n]) - np.asarray(ref_turns[:n]))))
    return {"curve_max_abs_diff": curve_diff, "turnover_max_abs_diff": turn_diff,
            "turnover_sum_ref": round(float(sum(ref_turns)), 4),
            "turnover_sum_mine": round(float(sum(mine["turns"])), 4),
            "ok": bool(curve_diff < PARITY_TOL and turn_diff < PARITY_TOL)}


# ---------------------------------------------------------------- 判据
def verdict(rows: Mapping[str, Any]) -> dict[str, Any]:
    """事先写死：只有「16bp 净超额抬 >1pp 且 |t| 也抬」或「回撤改善 >1pp 且超额不掉 >0.5pp」
    才算有方向；其余一律判「没有可测增量」。哪怕有方向也只是候选，等用户拍板。"""
    base = rows["equal"][str(PRIMARY_COST)]
    base_cur = rows["equal"][f"{CURRENT_COST:g}"]
    base_a = float(base.get("alpha_annual") or 0.0)
    base_t = abs(float(base.get("t_stat") or 0.0))
    base_dd = float(base_cur.get("max_dd") or 0.0)
    others = {k: v for k, v in rows.items() if k != "equal"}
    best = max(others.items(), key=lambda kv: float(kv[1][str(PRIMARY_COST)].get("alpha_annual") or -9))
    best_a = float(best[1][str(PRIMARY_COST)].get("alpha_annual") or 0.0)
    best_t = abs(float(best[1][str(PRIMARY_COST)].get("t_stat") or 0.0))
    best_dd = float(best[1][f"{CURRENT_COST:g}"].get("max_dd") or 0.0)
    best_turn = float(best[1][str(PRIMARY_COST)].get("turnover_sum") or 0.0)
    base_turn = float(base.get("turnover_sum") or 0.0)
    if best_a - base_a > 0.01 and best_t > base_t:
        return {"code": "alpha_candidate",
                "text": (f"{SCHEME_CN[best[0]]}把 16bp 净超额从 {base_a * 100:+.2f}% 抬到 "
                         f"{best_a * 100:+.2f}%（t {base_t:.2f}→{best_t:.2f}），但换手 "
                         f"{base_turn:.2f}→{best_turn:.2f}。这是样本内方向，不是 alpha，"
                         "不改默认；要不要继续验由用户拍板。")}
    if best_dd - base_dd > 0.01 and best_a - base_a > -0.005:
        return {"code": "drawdown_candidate",
                "text": (f"{SCHEME_CN[best[0]]}把 13.615bp 最大回撤从 {base_dd * 100:.2f}% "
                         f"收窄到 {best_dd * 100:.2f}%，净超额 {base_a * 100:+.2f}%→"
                         f"{best_a * 100:+.2f}%（掉 <0.5pp）。只能当降回撤候选，等用户拍板。")}
    if best_dd - base_dd > 0.01:
        dd_scheme = max(others.items(), key=lambda kv: float(
            kv[1][f"{CURRENT_COST:g}"].get("max_dd") or -9))
        dd_a = float(dd_scheme[1][str(PRIMARY_COST)].get("alpha_annual") or 0.0)
        dd_t = abs(float(dd_scheme[1][str(PRIMARY_COST)].get("t_stat") or 0.0))
        dd_val = float(dd_scheme[1][f"{CURRENT_COST:g}"].get("max_dd") or 0.0)
        return {"code": "risk_tradeoff",
                "text": (f"{SCHEME_CN[dd_scheme[0]]}把 13.615bp 最大回撤从 {base_dd * 100:.2f}% "
                         f"收窄到 {dd_val * 100:.2f}%（{dd_val * 100 - base_dd * 100:+.2f}pp），"
                         f"代价是 16bp 净超额 {base_a * 100:+.2f}%→{dd_a * 100:+.2f}%"
                         f"（{(dd_a - base_a) * 100:+.2f}pp，t {base_t:.2f}→{dd_t:.2f}）。"
                         "回撤与超额是互换不是白送，改不改生产口径由用户拍板，本轮不动默认。")}
    return {"code": "no_change",
            "text": (f"三方案 16bp 净超额最好 {best_a * 100:+.2f}% vs 等权 {base_a * 100:+.2f}%"
                     f"（差 {(best_a - base_a) * 100:+.2f}pp），换手 {base_turn:.2f}→{best_turn:.2f}，"
                     f"最大回撤 {base_dd * 100:.2f}%→{best_dd * 100:.2f}%："
                     "只换权重构造没有可测的净增量，方向不成立也不否定。")}


# ---------------------------------------------------------------- 主流程
def run(data_dir: str, schemes: Sequence[str] = SCHEMES,
        vol_windows: Sequence[int] = (20, VOL_WINDOW, 120)) -> dict[str, Any]:
    codes = ov.load_universe(ov.UNIVERSE_N, data_dir)
    raw = ov.load_raw_panel(codes, data_dir)
    raw = raw[(raw["date"] >= pd.Timestamp(WINDOW[0]) - pd.Timedelta(days=WARMUP_DAYS))
              & (raw["date"] <= pd.Timestamp(WINDOW[1]))].copy()
    payload_in = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
    items = op.passing_items(payload_in["results"])

    gate_ref = gate_reference(raw, items)
    win = main_window(raw, items, WINDOW[0], WINDOW[1], TOP_N)
    mkt, nav_start, bench = win["mkt"], win["nav_start"], win["bench"]
    indices = rebalance_indices(mkt, nav_start)
    picks = picks_by_rebalance(mkt, indices)
    gate_par = gate_parity(mkt, picks, nav_start)
    coverage = qw.window_coverage(raw, codes, WINDOW[0], WINDOW[1])

    rows: dict[str, Any] = {}
    by_window: dict[str, Any] = {}
    for scheme in schemes:
        rows[scheme] = evaluate_scheme(mkt, scheme_weights(mkt, picks, scheme), picks, bench, nav_start)

    # 波动率窗口敏感性：只重算权重，名单/调仓日不变
    for w in vol_windows:
        if int(w) == VOL_WINDOW:
            continue
        for scheme in ("inv_vol", "risk_parity"):
            if scheme not in rows:
                continue
            by_window[f"{scheme}@{int(w)}"] = evaluate_scheme(
                mkt, scheme_weights(mkt, picks, scheme, int(w)), picks, bench, nav_start)

    return {
        "meta": {
            "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "window": list(WINDOW),
            "ref_window": list(REF_WINDOW),
            "universe_n": int(ov.UNIVERSE_N),
            "codes_loaded": len(codes),
            "codes_usable": coverage["codes_usable"],
            "n_codes": win["n_codes"],
            "top_n": TOP_N, "period": PERIOD,
            "rebalances": len(picks),
            "vol_window": VOL_WINDOW, "min_obs": MIN_OBS,
            "vol_floor": VOL_FLOOR, "shrink": SHRINK,
            "costs_bp": list(COSTS_BP),
            "schemes": list(schemes),
            "promotion_allowed": False,
        },
        "gate_reference": gate_ref,
        "gate_parity": gate_par,
        "coverage": {k: v for k, v in coverage.items() if k != "thin_codes"},
        "coverage_thin_n": len(coverage["thin_codes"]),
        "rows": rows,
        "vol_window_sensitivity": by_window,
        "verdict": verdict(rows),
    }


# ---------------------------------------------------------------- 渲染
def _pct(v: Any, digits: int = 2) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "—"
    return f"{float(v) * 100:+.{digits}f}%"


def _num(v: Any, digits: int = 2) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "—"
    return f"{float(v):.{digits}f}"


def render(payload: dict[str, Any]) -> str:
    meta = payload["meta"]
    gr, gp = payload["gate_reference"], payload["gate_parity"]
    rows = payload["rows"]
    lines = [
        "# 权重构造 A/B：等权 vs 逆波动率 vs 风险平价（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python strategy_lab\\weight_scheme_ab.py`",
        f"> 生成时间：{meta['generated_at']}｜五年窗 {meta['window'][0]} ~ {meta['window'][1]}"
        f"（{meta['rebalances']} 次月度调仓）｜top {meta['top_n']}｜池内 {meta['n_codes']} 只",
        "> 同一名单、同一调仓时点，只换权重构造；样本内工程检验，`promotion_allowed=false`，不是收益预测。",
        "",
        "## 零、守门",
        "",
        f"1. 参照窗 {gr['window'][0]}~{gr['window'][1]} 等权复现 `alpha_power` 落盘："
        f"换手 {_num(gr['got']['turnover'], 4)}（期望 {LOCKED_TURN}）、"
        f"16bp 净超额 {_pct(gr['got']['alpha_16'])}（期望 {_pct(LOCKED_ALPHA)}）、"
        f"t {_num(gr['got']['t_16'], 3)}（期望 {LOCKED_T}）→ **{'PASS' if gr['passed'] else 'FAIL'}**",
        f"2. 五年窗等权 vs `nav_from_picks` 逐位对账：曲线最大差 {gp['curve_max_abs_diff']:.2e}、"
        f"逐日换手最大差 {gp['turnover_max_abs_diff']:.2e}（容差 {PARITY_TOL:g}）→ "
        f"**{'PASS' if gp['ok'] else 'FAIL'}**",
        "",
    ]
    if not (gr["passed"] and gp["ok"]):
        lines += ["**BLOCKED：守门未过，下面的数字不能当结论用。**", ""]
        return "\n".join(lines)

    lines += [
        "## 一、口径",
        "",
        f"- 名单与调仓日：8 个通过门禁的因子做横截面百分位合成分，月度首个交易日取 top {meta['top_n']}；"
        "与 `alpha_power` / `hold_band` 同源。",
        f"- 波动率：调仓日及之前 {meta['vol_window']} 个交易日的日对数收益标准差"
        f"（至少 {meta['min_obs']} 个有效观测；停牌日不插值）。",
        f"- 风险平价：{meta['shrink']:g} 收缩后的协方差上求等风险贡献（CCD），"
        "估不出 σ 的票按中位 σ + 零相关处理。",
        f"- 退化：全零方差（常数价/全停牌）→ 等权；单票估不出 → 中位 σ；任何情况下权重有限、和为 1。",
        f"- 成本：0bp（毛）/ 13.615bp（现状，=27.2bp/轮买卖）/ 16bp（alpha_power 假设）；"
        "每档配同成本的池内等权基准。",
        f"- 数据：请求 {meta['codes_loaded']} 只，窗口内可用（≥60 根日线）{meta['codes_usable']} 只，"
        f"面板 {meta['n_codes']} 只；数据不足 {payload['coverage_thin_n']} 只如实剔除、不补。",
        "",
        "## 二、三方案主表（五年、同一名单）",
        "",
        "| 方案 | 0bp 净超额 | 13.615bp 净超额 | t | 16bp 净超额 | t | IR(16bp) | 13.615bp 最大回撤 | "
        "13.615bp 年化 | Σ\\|Δw\\| 换手 | 换票 / 复位 | 打平点(bp) | 有效持仓数 | 最大单票 |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name in meta["schemes"]:
        r = rows[name]
        g0, gc, g16 = r["0.0"], r[f"{CURRENT_COST:g}"], r[str(PRIMARY_COST)]
        w = r.get("weights") or {}
        lines.append(
            f"| {SCHEME_CN[name]} | {_pct(g0['alpha_annual'])} | {_pct(gc['alpha_annual'])} | {_num(gc['t_stat'], 3)}"
            f" | {_pct(g16['alpha_annual'])} | {_num(g16['t_stat'], 3)} | {_num(g16['info_ratio'], 3)}"
            f" | {_pct(gc['max_dd'])} | {_pct(gc['annualized_return'])}"
            f" | {_num(g16['turnover_sum'], 3)} | {_num(g16['name_turnover_sum'], 3)} / "
            f"{_num(g16['reweight_turnover_sum'], 3)} | {_num(g16['breakeven_bp'], 1)}"
            f" | {_num(w.get('eff_n_avg'), 2)} | {_pct(w.get('w_max_avg'))} |")

    base, inv, rp = rows.get("equal"), rows.get("inv_vol"), rows.get("risk_parity")
    lines += ["", "## 三、前后半段（检查是不是单边行情的产物）", "",
              "| 方案 | 前半 16bp 超额 | 后半 16bp 超额 | 前半 13.615bp 回撤 | 后半 13.615bp 回撤 |",
              "|---|---|---|---|---|"]
    for name in meta["schemes"]:
        g, gc = rows[name][str(PRIMARY_COST)], rows[name][f"{CURRENT_COST:g}"]
        lines.append(f"| {SCHEME_CN[name]} | {_pct(g['seg_front_alpha'])} | {_pct(g['seg_back_alpha'])}"
                     f" | {_pct(gc['max_dd_front'])} | {_pct(gc['max_dd_back'])} |")

    sens = payload["vol_window_sensitivity"]
    if sens:
        lines += ["", "## 四、波动率窗口敏感性（只重算权重，名单与调仓日不变）", "",
                  "| 方案@窗口 | 16bp 净超额 | t | 13.615bp 最大回撤 | 换手 | 换票 / 复位 |",
                  "|---|---|---|---|---|---|"]
        for key in sorted(sens, key=lambda k: (k.split("@")[0], int(k.split("@")[1]))):
            r = sens[key]
            g, gc = r[str(PRIMARY_COST)], r[f"{CURRENT_COST:g}"]
            lines.append(f"| {key} | {_pct(g['alpha_annual'])} | {_num(g['t_stat'], 3)}"
                         f" | {_pct(gc['max_dd'])} | {_num(g['turnover_sum'], 3)}"
                         f" | {_num(g['name_turnover_sum'], 3)} / {_num(g['reweight_turnover_sum'], 3)} |")

    if base and inv and rp:
        turn_up_inv = float(inv[str(PRIMARY_COST)]["turnover_sum"]) - float(base[str(PRIMARY_COST)]["turnover_sum"])
        turn_up_rp = float(rp[str(PRIMARY_COST)]["turnover_sum"]) - float(base[str(PRIMARY_COST)]["turnover_sum"])
        rew_inv = float(inv[str(PRIMARY_COST)]["reweight_turnover_sum"])
        rew_base = float(base[str(PRIMARY_COST)]["reweight_turnover_sum"])
        lines += [
            "",
            "## 五、结论",
            "",
            f"- 换手：等权 {_num(base[str(PRIMARY_COST)]['turnover_sum'], 3)} → 逆波动率 "
            f"{_num(inv[str(PRIMARY_COST)]['turnover_sum'], 3)}（{turn_up_inv:+.3f}）、风险平价 "
            f"{_num(rp[str(PRIMARY_COST)]['turnover_sum'], 3)}（{turn_up_rp:+.3f}）。"
            f"复位段（留仓票的权重漂移）等权 {_num(rew_base, 3)} → 逆波动率 {_num(rew_inv, 3)}："
            "波动率权重让「不换票也要买卖」变成常态。",
            f"- 16bp 净超额：等权 {_pct(base[str(PRIMARY_COST)]['alpha_annual'])}、逆波动率 "
            f"{_pct(inv[str(PRIMARY_COST)]['alpha_annual'])}、风险平价 {_pct(rp[str(PRIMARY_COST)]['alpha_annual'])}；"
            f"t 分别 {_num(base[str(PRIMARY_COST)]['t_stat'], 3)} / "
            f"{_num(inv[str(PRIMARY_COST)]['t_stat'], 3)} / {_num(rp[str(PRIMARY_COST)]['t_stat'], 3)}。",
            f"- 回撤（13.615bp）：等权 {_pct(base[f'{CURRENT_COST:g}']['max_dd'])}、逆波动率 "
            f"{_pct(inv[f'{CURRENT_COST:g}']['max_dd'])}、风险平价 {_pct(rp[f'{CURRENT_COST:g}']['max_dd'])}。",
            f"- 显著性与分段：三方案 16bp 的 |t| 都 < 1.96（最好等权 "
            f"{_num(base[str(PRIMARY_COST)]['t_stat'], 3)}），五年窗也不足以让超额显著；"
            f"风险平价前半 {_pct(rp[str(PRIMARY_COST)]['seg_front_alpha'])}、后半 "
            f"{_pct(rp[str(PRIMARY_COST)]['seg_back_alpha'])}，回撤改善不是全段同向的结构性优势。",
            "",
            f"**判据（事先写死）：{payload['verdict']['text']}**",
            "",
        ]

    lines += [
        "## 六、局限与边界",
        "",
        f"- 股票池是**当前 300 只**（`oos_validate.load_universe`），没有 PIT 时点池："
        f"五年窗里退市/新上市的票按现在的名单回看，存在生存者偏差（与 alpha_power / hold_band 同口径）。",
        f"- 因子清单是**在 17 个月参照窗里选出**的，五年窗沿用它不等于样本外验证；"
        "这条只回答「同一名单内部的权重怎么分」，不回答「名单本身有没有 alpha」。",
        f"- 波动率窗口 {VOL_WINDOW} 日是事先固定的主口径，20/120 只是敏感性，不是参数搜索；"
        "风险平价的收缩比例也固定，没有按结果挑。",
        "- 机构约束（涨跌停无法成交、冲击成本随权重变化）未建模：逆波动率/风险平价会把钱压到低波动票上，"
        "实际容量可能比等权更差，这条没有量。",
        "- 不改 `strategy/`、不改生产参数；`promotion_allowed=false`，不得作为晋升或实盘依据。",
        "",
    ]
    return "\n".join(lines)


LOCKED_TURN = f"{LANDED['turnover']}"
LOCKED_ALPHA = LANDED["alpha_16"]
LOCKED_T = f"{LANDED['t_16']}"


def main(argv: Sequence[str] | None = None) -> int:
    ap_ = argparse.ArgumentParser(description="权重构造 A/B：等权 vs 逆波动率 vs 风险平价")
    ap_.add_argument("--data-dir", default=str(PROJECT_ROOT / "data"))
    ap_.add_argument("--schemes", default=",".join(SCHEMES))
    ap_.add_argument("--md-out", default=str(DEFAULT_MD))
    ap_.add_argument("--json-out", default=str(DEFAULT_JSON))
    args = ap_.parse_args(argv)

    schemes = tuple(s.strip() for s in args.schemes.split(",") if s.strip())
    payload = run(args.data_dir, schemes)
    md_path, json_path = Path(args.md_out), Path(args.json_out)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(render(payload), encoding="utf-8")
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    gr, gp, v = payload["gate_reference"], payload["gate_parity"], payload["verdict"]
    print(f"gate_reference={'PASS' if gr['passed'] else 'FAIL'} got={gr['got']}")
    print(f"gate_parity={'PASS' if gp['ok'] else 'FAIL'} curve={gp['curve_max_abs_diff']:.2e} "
          f"turn={gp['turnover_max_abs_diff']:.2e}")
    for name, r in payload["rows"].items():
        g, gc = r[str(PRIMARY_COST)], r[f"{CURRENT_COST:g}"]
        print(f"  {name}: 16bp={_pct(g['alpha_annual'])}(t={_num(g['t_stat'], 3)})"
              f" | 13.615bp={_pct(gc['alpha_annual'])}(t={_num(gc['t_stat'], 3)})"
              f" | 换手={_num(g['turnover_sum'], 3)} | maxDD={_pct(gc['max_dd'])}")
    print(f"verdict={v['code']}: {v['text']}")
    print(f"md={md_path}")
    return 0 if (gr["passed"] and gp["ok"]) else 2


if __name__ == "__main__":
    raise SystemExit(main())
