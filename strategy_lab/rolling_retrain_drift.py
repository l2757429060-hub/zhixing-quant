"""strategy_lab/rolling_retrain_drift.py — 滚动重训漂移观测（q-415）

问题：生产现在用的是**一次性冻结**的池子（8 个 OOS 通过因子、等权百分位合成）。
如果真实做法是「每 3 年重训一次、权重按训练段 IC 重估」，那么重训出来的因子集合、
权重与参数会不会随时间大幅漂移？漂得厉害，说明「这份冻结名单」本身也是某一期的
偶然产物；漂得轻，才谈得上「这套 alpha 结构稳定」。

做法（训练段只用训练段，测试段只用测试段，不交叉）：
- 候选池：`reports/oos_ledger_2026_results.json` 里全部 26 条候选（不是只用已通过的 8 条，
  否则等于拿样本外结果反推名单），全部价量类表达式；
- 滚窗：训练 3 年 → 测试 1 年，步长 1 年，测试段 2023 / 2024 / 2025 / 2026（2026 为不完整年）；
- 重训内容（每窗独立、只用训练段数据）：
  1) **因子筛选**：训练段每个调仓月首日算一次横截面 Spearman rank IC（对 21 个交易日
     前向收益），按 |mean_IC| ≥ 0.02 且 |t| ≥ 1.0 入选，最多取 |t| 最大的 8 个；
     不足 3 个时回落取 |t| 前 3（标 `fallback=true`，不许静默放大样本）；
  2) **权重**：主口径按 |mean_IC| 归一化（`ic`），对照组等权（`equal`）；
  3) **参数**：`top_n` 在 {20,30,40} 里按训练段 16bp 净超额最大者选用；
- 测试：把选出的因子集合/权重/top_n 冻住，跑测试年，月度调仓、买入持有、16bp 双边成本；
  连续重训净值**跨年拼接**（每年切换一次配置，切换当天的换手自然记在当年）；
- 对照：生产静态口径（8 条通过因子、等权、top30）在同段同成本下重跑；
- 漂移指标：相邻两窗的因子集合 Jaccard、权重向量 L1 距离、top_n 是否变、集合变动个数；
- 换手代价：重训净值与静态净值的逐年 Σ|Δw| 之差，以及配置切换年的换手台阶。

口径：样本内工程检验，不是收益预测；`promotion_allowed=false`；不碰 `strategy/`。
候选池本身是在 2025-07~2026-12 的 OOS 段里筛过的，所以**测试段与该 OOS 段重叠的年份
（2025、2026）带有池子前视偏差**，报告中单独标出，不能当独立验证。

用法::

    .venv\\Scripts\\python.exe strategy_lab\\rolling_retrain_drift.py
    .venv\\Scripts\\python.exe strategy_lab\\rolling_retrain_drift.py --years 2024,2025,2026
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research import quarterly_permutation_test as qp  # noqa: E402
from scripts import combo_cohort as cc  # noqa: E402
from scripts import hold_band as hb  # noqa: E402
from scripts import oos_portfolio as op  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402
from scripts import rebalance_freq as rf  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "rolling_retrain_drift_2026.md"
DEFAULT_JSON = PROJECT_ROOT / "reports" / "rolling_retrain_drift_2026.json"
RESULTS_JSON = PROJECT_ROOT / "reports" / "oos_ledger_2026_results.json"

TRAIN_YEARS = 3
TEST_SPAN = ("2023-01-01", "2026-12-04")
HORIZON = 21                    # 前向收益窗口（≈1 个月，与月度调仓对齐）
MIN_NAMES = 30                  # 单日横截面少于 30 只 → 该日 IC 不计
IC_MIN_ABS = 0.02               # 入选门槛：|mean IC|
IC_T_MIN = 1.0                  # 入选门槛：|t|
MAX_FACTORS = 8
MIN_FACTORS = 3
TOP_N_CANDIDATES = (20, 30, 40)
PRIMARY_COST = 16.0             # 与 alpha_power 同口径（双边每单位 Σ|Δw|）
GROSS_COST = 0.0
BASELINE_TOP_N = 30
OOS_START = "2025-07-01"        # 候选池的 OOS 段起点（重叠年份要标前视偏差）


# ---------------------------------------------------------------- 窗口（纯函数）
def plan_windows(test_years: Sequence[int], train_years: int = TRAIN_YEARS) -> list[dict[str, Any]]:
    """训练 3 年 → 测试 1 年的滚窗清单；年份不足训练长度直接跳过（不补、不缩）。"""
    out: list[dict[str, Any]] = []
    ty = int(train_years)
    if ty <= 0:
        raise ValueError("train_years 必须为正")
    for y in sorted({int(x) for x in test_years}):
        out.append({"test_year": y,
                    "train_start": f"{y - ty}-01-01",
                    "train_end": f"{y - 1}-12-31",
                    "test_start": f"{y}-01-01",
                    "test_end": f"{y}-12-31"})
    return out


def window_gap(win: Mapping[str, Any], data_start: str, data_end: str) -> dict[str, Any]:
    """窗口与真实数据范围的重叠情况：训练段不足/无重叠时必须能被显式看出来。"""
    train_lo, train_hi = str(win["train_start"]), str(win["train_end"])
    test_lo, test_hi = str(win["test_start"]), str(win["test_end"])
    t_lo, t_hi = max(train_lo, data_start), min(train_hi, data_end)
    n_lo, n_hi = max(test_lo, data_start), min(test_hi, data_end)
    train_days = int((pd.Timestamp(t_hi) - pd.Timestamp(t_lo)).days) if t_hi >= t_lo else 0
    test_days = int((pd.Timestamp(n_hi) - pd.Timestamp(n_lo)).days) if n_hi >= n_lo else 0
    return {"train_effective": (t_lo, t_hi) if train_days > 0 else None,
            "test_effective": (n_lo, n_hi) if test_days > 0 else None,
            "train_days": train_days, "test_days": test_days,
            "train_short": train_days < 365 * 2,       # 训练段不足 2 年 → 标出来
            "ok": train_days > 0 and test_days > 0}


def overlaps_oos(test_year: int, oos_start: str = OOS_START) -> bool:
    """测试年是否与候选池的 OOS 筛选段重叠（重叠 = 结论带前视偏差）。"""
    return int(test_year) >= int(str(oos_start)[:4])


# ---------------------------------------------------------------- IC（纯函数）
def rank_ic_one(factor: pd.Series, forward: pd.Series, min_names: int = MIN_NAMES) -> float:
    """单日横截面 Spearman rank IC；样本不足/方差为零 → NaN（不当 0 处理）。"""
    pair = pd.DataFrame({"f": factor, "r": forward}).dropna()
    if len(pair) < int(min_names):
        return float("nan")
    rf_ = pair["f"].rank(pct=True)
    rr = pair["r"].rank(pct=True)
    if rf_.std(ddof=0) == 0 or rr.std(ddof=0) == 0:
        return float("nan")
    return float(np.corrcoef(rf_.to_numpy(), rr.to_numpy())[0, 1])


def ic_stats(ic: Sequence[float]) -> dict[str, Any]:
    """IC 序列 → mean / std / t / icir / 正比例；有效样本 <3 → 指标全 None。"""
    arr = np.asarray([x for x in ic if x is not None and np.isfinite(float(x))], dtype=float)
    n = int(arr.size)
    if n < 3:
        return {"n": n, "mean": None, "std": None, "t": None, "icir": None,
                "positive_ratio": None}
    mean = float(arr.mean())
    std = float(arr.std(ddof=1))
    t = mean / std * math.sqrt(n) if std > 0 else None
    return {"n": n, "mean": round(mean, 6), "std": round(std, 6),
            "t": None if t is None else round(float(t), 4),
            "icir": None if t is None else round(float(t), 4),
            "positive_ratio": round(float((arr > 0).mean()), 4)}


def select_factors(stats: Mapping[str, Mapping[str, Any]],
                   min_abs_ic: float = IC_MIN_ABS, min_t: float = IC_T_MIN,
                   max_n: int = MAX_FACTORS, min_n: int = MIN_FACTORS) -> dict[str, Any]:
    """按 |mean IC| 与 |t| 双门槛选因子，按 |t| 降序取前 max_n；不足 min_n 时回落。

    回落只取 |t| 前 min_n 个（训练段内），并置 ``fallback=True``——样本不足不放大阈值。
    """
    row: list[tuple[str, float, float]] = []
    for key, blk in stats.items():
        mean_ic, t = blk.get("mean"), blk.get("t")
        if mean_ic is None or t is None:
            continue
        row.append((key, float(mean_ic), float(t)))
    passed = [r for r in row if abs(r[1]) >= min_abs_ic and abs(r[2]) >= min_t]
    fallback = False
    if len(passed) < min_n:
        fallback = True
        passed = sorted(row, key=lambda r: abs(r[2]), reverse=True)[:min_n]
    chosen = sorted(passed, key=lambda r: abs(r[2]), reverse=True)[:max_n]
    return {"factors": [{"id": k, "mean_ic": round(m, 6), "t": round(t, 4),
                         "direction": 1 if m >= 0 else -1} for k, m, t in chosen],
            "fallback": bool(fallback),
            "n_passed": len([r for r in row if abs(r[1]) >= min_abs_ic and abs(r[2]) >= min_t]),
            "n_candidates": len(row)}


def ic_weights(factors: Sequence[Mapping[str, Any]], mode: str = "ic") -> dict[str, float]:
    """权重：``ic`` 按 |mean IC| 归一化；``equal`` 等分。全零退化为等权（不产生 NaN）。"""
    ids = [str(f["id"]) for f in factors]
    if not ids:
        return {}
    if mode == "equal":
        return {k: 1.0 / len(ids) for k in ids}
    if mode != "ic":
        raise ValueError(f"未知权重模式：{mode}")
    raw = {str(f["id"]): abs(float(f.get("mean_ic") or 0.0)) for f in factors}
    total = sum(raw.values())
    if total <= 0:
        return {k: 1.0 / len(ids) for k in ids}
    return {k: v / total for k, v in raw.items()}


def jaccard(a: Sequence[str], b: Sequence[str]) -> float | None:
    """两个因子集合的 Jaccard；两个都空 → None（不报 1.0 冒充「完全一致」）。"""
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return None
    return round(len(sa & sb) / len(sa | sb), 4)


def weight_l1(w_prev: Mapping[str, float], w_next: Mapping[str, float]) -> float:
    """相邻两窗权重向量的 L1 距离（并集口径，缺失记 0）；一边全空 → None。"""
    if not w_prev and not w_next:
        return None
    keys = set(w_prev) | set(w_next)
    return round(float(sum(abs(float(w_prev.get(k, 0.0)) - float(w_next.get(k, 0.0)))
                           for k in keys)), 6)


def composite_scores(factor_df: pd.DataFrame, weights: Mapping[str, float],
                     directions: Mapping[str, int]) -> pd.Series:
    """加权百分位合成：每日横截面 rank(pct) × direction × 权重，缺失按可用权重归一。

    某日全部因子缺失 → 该日分数全 NaN（不做 0 填充，0 会伪造中间名次）。
    """
    pieces: list[pd.Series] = []
    wsum: list[pd.Series] = []
    for key, w in weights.items():
        if key not in factor_df.columns:
            continue
        ranked = factor_df[key].groupby(level="date").rank(pct=True) * float(directions.get(key, 1))
        pieces.append(ranked * float(w))
        wsum.append(ranked.notna().astype(float) * float(w))
    if not pieces:
        return pd.Series(dtype=float)
    num = pd.concat(pieces, axis=1).sum(axis=1, min_count=1)
    den = pd.concat(wsum, axis=1).sum(axis=1)
    return num / den.where(den > 0)


def forward_return_matrix(close: pd.DataFrame, horizon: int = HORIZON) -> pd.DataFrame:
    """前向收益矩阵（行=日、列=票）：``close[i+h]/close[i]-1``；缺价/非正 → NaN。"""
    h = int(horizon)
    if h <= 0:
        raise ValueError("horizon 必须为正")
    arr = close.to_numpy(dtype=float)
    out = np.full(arr.shape, np.nan)
    if arr.shape[0] > h:
        out[: arr.shape[0] - h] = arr[h:] / np.where(arr[: arr.shape[0] - h] > 0,
                                                    arr[: arr.shape[0] - h], np.nan) - 1.0
    return pd.DataFrame(out, index=close.index, columns=close.columns)


def monthly_ic_dates(dates: Sequence[pd.Timestamp]) -> list[pd.Timestamp]:
    """训练段每月首个交易日（非重叠采样，避免 21 日前向窗口互相覆盖把 t 吹大）。"""
    out: list[pd.Timestamp] = []
    prev = None
    for d in dates:
        d = pd.Timestamp(d)
        key = (d.year, d.month)
        if prev != key:
            out.append(d)
            prev = key
    return out


# ---------------------------------------------------------------- 面板 / 净值
def slice_market(base: "hb.Market", lo: int, hi: int) -> "hb.Market":
    """按 index 区间切 Market（价格、日期、排名一起切，cidx 不变）。"""
    dates = base.dates[lo:hi]
    return hb.Market(dates=list(dates), codes=list(base.codes),
                     price=base.price[lo:hi, :].copy(),
                     rankings={d: base.rankings.get(d, []) for d in dates},
                     cidx=dict(base.cidx))


def market_with_rankings(base: "hb.Market", rankings: Mapping[pd.Timestamp, Sequence[str]]) -> "hb.Market":
    """同一份价格矩阵，换一套逐日排名（跨年拼接用：每年一份配置）。"""
    merged = {d: list(rankings.get(d, [])) for d in base.dates}
    return hb.Market(dates=list(base.dates), codes=list(base.codes), price=base.price,
                     rankings=merged, cidx=dict(base.cidx))


def rankings_from_scores(scores: pd.Series, dates: Sequence[pd.Timestamp]) -> dict[pd.Timestamp, list[str]]:
    """逐日排名：分数降序、同分按代码升序（与 oos_portfolio 的选取一致）。"""
    out: dict[pd.Timestamp, list[str]] = {}
    if scores.empty:
        return out
    frame = scores.rename("factor").reset_index()
    frame.columns = ["code", "date", "factor"]
    frame["date"] = pd.to_datetime(frame["date"]).dt.normalize()
    keep = set(pd.Timestamp(d) for d in dates)
    for d, sub in frame[frame["date"].isin(keep)].groupby("date"):
        sub = sub.dropna(subset=["factor"])
        out[pd.Timestamp(d)] = list(sub.sort_values(["factor", "code"],
                                                    ascending=[False, True])["code"])
    return out


def nav_on(mkt: "hb.Market", top_n: int, cost_bp: float,
           turns_out: list[float] | None = None) -> dict[str, Any]:
    """月度调仓、无缓冲带、买入持有的净值（与 hold_band 同引擎，等权 top_n）。

    ``hold_band.nav_with_band`` 直接返回曲线 list；这里统一包成 ``{"curve", "turns"}``，
    免得调用方还要记得它是 list（q-415 初版就踩过）。
    """
    turns: list[float] = []
    curve = hb.nav_with_band(mkt, top_n=int(top_n), unit_cost=float(cost_bp) / 1e4,
                             buffer=0.0, min_hold_days=0, period=1, period_offset=0,
                             turns_out=turns)
    if turns_out is not None:
        turns_out.extend(turns)
    return {"curve": list(curve), "turns": turns}


def bench_curve(panel_inside: pd.DataFrame, n_codes: int, cost_bp: float) -> list[float]:
    return rf.bench_at(panel_inside, n_codes, float(cost_bp))


def segment_return(curve: Sequence[float], lo: int, hi: int) -> float | None:
    """[lo, hi) 收益（分母取 lo 前一格）；区间非法 → None。"""
    if hi <= lo or lo < 0 or hi > len(curve):
        return None
    base = float(curve[lo - 1]) if lo > 0 else float(curve[0])
    if base <= 0:
        return None
    return float(curve[hi - 1]) / base - 1.0


def index_at_or_after(dates: Sequence[pd.Timestamp], ts: pd.Timestamp | str) -> int:
    """第一个 ≥ ts 的交易日在 ``dates`` 里的下标（越界给 len）。"""
    arr = np.asarray([np.datetime64(pd.Timestamp(d)) for d in dates])
    return int(np.searchsorted(arr, np.datetime64(pd.Timestamp(ts)), side="left"))


def index_after(dates: Sequence[pd.Timestamp], ts: pd.Timestamp | str) -> int:
    """最后一个 ≤ ts 的交易日之后一位（右开区间端点；越界给 len）。"""
    arr = np.asarray([np.datetime64(pd.Timestamp(d)) for d in dates])
    return int(np.searchsorted(arr, np.datetime64(pd.Timestamp(ts)), side="right"))


# ---------------------------------------------------------------- 重训（单窗）
def build_factor_matrix(raw: pd.DataFrame, items: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    """26 条候选表达式一次算完，返回 index=(code,date)、columns=item id 的因子矩阵。"""
    series: dict[str, pd.Series] = {}
    for item in items:
        frame = ov.attach_factor(raw, item["expression"])
        s = frame.set_index(["code", "date"])["factor"]
        series[str(item["id"])] = s
    mat = pd.DataFrame(series)
    mat.index = mat.index.set_levels(pd.to_datetime(mat.index.levels[1]), level="date")
    return mat


# ---------------------------------------------------------------- 主流程
def run(data_dir: str, test_years: Sequence[int] | None = None,
        weight_mode: str = "ic", cost_bp: float = PRIMARY_COST) -> dict[str, Any]:
    codes = ov.load_universe(ov.UNIVERSE_N, data_dir)
    raw = ov.load_raw_panel(codes, data_dir)
    raw = raw[(raw["date"] >= pd.Timestamp("2020-01-01"))
              & (raw["date"] <= pd.Timestamp(TEST_SPAN[1]))].copy()
    payload_in = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
    items = list(payload_in["results"])
    passing = op.passing_items(items)

    factor_df = build_factor_matrix(raw, items)
    close = raw.pivot_table(index="date", columns="code", values="close", aggfunc="last")
    close = close.where(close > 0).sort_index()
    fwd = forward_return_matrix(close)

    years = list(test_years) if test_years else [2023, 2024, 2025, 2026]
    windows = plan_windows(sorted(years))
    data_start = raw["date"].min().strftime("%Y-%m-%d")
    data_end = raw["date"].max().strftime("%Y-%m-%d")

    # 训练段 IC 只在这些「每月首个交易日」采样（互不重叠），一次切好横截面复用
    have_dates = set(factor_df.index.get_level_values("date"))
    sections: dict[pd.Timestamp, pd.DataFrame] = {}
    for d in monthly_ic_dates(list(fwd.index)):
        if d in have_dates and d in fwd.index:
            sections[pd.Timestamp(d)] = factor_df.xs(pd.Timestamp(d), level="date")

    per_window: list[dict[str, Any]] = []
    rank_by_year: dict[int, dict[pd.Timestamp, list[str]]] = {}
    for win in windows:
        gap = window_gap(win, data_start, data_end)
        rec: dict[str, Any] = {"plan": win, "gap": gap}
        if not gap["ok"]:
            rec["error"] = "窗口与数据无重叠"
            per_window.append(rec)
            continue
        t_lo, t_hi = gap["train_effective"]
        ic_dates = [d for d in sections
                    if pd.Timestamp(t_lo) <= d <= pd.Timestamp(t_hi)
                    and d + pd.Timedelta(days=HORIZON) <= pd.Timestamp(t_hi)]
        stats = {}
        for key in factor_df.columns:
            ics = []
            for d in ic_dates:
                sec = sections.get(d)
                if sec is None:
                    continue
                ics.append(rank_ic_one(sec[key], fwd.loc[d]))
            stats[key] = ic_stats(ics)
        sel = select_factors(stats)
        weights = ic_weights(sel["factors"], weight_mode)
        rec.update({"ic_stats": stats, "selection": sel, "weights": weights,
                    "n_ic_dates": len(ic_dates),
                    "overlaps_oos": overlaps_oos(win["test_year"])})
        per_window.append(rec)

    # ---- 训练段选 top_n + 测试年排名
    test_lo, test_hi = pd.Timestamp(TEST_SPAN[0]), pd.Timestamp(TEST_SPAN[1])
    base_panel = raw.copy()
    base_panel["factor"] = 0.0            # 只为建 Market（价格矩阵与日期）
    base_mkt = hb.Market.from_panel(base_panel)
    nav_start = next((i for i, d in enumerate(base_mkt.dates) if d >= test_lo), None)
    if nav_start is None:
        raise ValueError("测试区间没有数据")
    span_dates = base_mkt.dates[nav_start:]

    for rec in per_window:
        if rec.get("error"):
            continue
        win, gap = rec["plan"], rec["gap"]
        sel, weights = rec["selection"], rec["weights"]
        directions = {str(f["id"]): int(f["direction"]) for f in sel["factors"]}
        scores = composite_scores(factor_df, weights, directions)
        full_rank = rankings_from_scores(scores, base_mkt.dates)

        # 训练段选 top_n
        tr_lo = index_at_or_after(base_mkt.dates, gap["train_effective"][0])
        tr_hi = index_after(base_mkt.dates, gap["train_effective"][1])
        tr_mkt = hb.Market(dates=base_mkt.dates[tr_lo:tr_hi], codes=base_mkt.codes,
                           price=base_mkt.price[tr_lo:tr_hi],
                           rankings={d: full_rank.get(d, []) for d in base_mkt.dates[tr_lo:tr_hi]},
                           cidx=dict(base_mkt.cidx))
        tr_panel = raw[(raw["date"] >= gap["train_effective"][0])
                       & (raw["date"] <= gap["train_effective"][1])].copy()
        tr_panel["factor"] = 0.0          # 基准只按 close 等权买入持有，factor 列只为满足口径
        n_codes = int(tr_panel["code"].nunique())
        best: dict[str, Any] | None = None
        for n in TOP_N_CANDIDATES:
            curve = nav_on(tr_mkt, n, cost_bp)["curve"]
            bench = bench_curve(tr_panel, n_codes, cost_bp)
            alpha = segment_return(curve, 0, min(len(curve), len(bench))) or 0.0
            b_alpha = segment_return(bench, 0, min(len(curve), len(bench))) or 0.0
            excess = float(alpha) - float(b_alpha)
            cand = {"top_n": int(n), "train_excess": round(excess, 6)}
            if best is None or cand["train_excess"] > best["train_excess"]:
                best = cand
        rec["top_n"] = int(best["top_n"]) if best else BASELINE_TOP_N
        rec["train_excess"] = best["train_excess"] if best else None

        y = int(win["test_year"])
        ys, ye = pd.Timestamp(f"{y}-01-01"), pd.Timestamp(f"{y}-12-31")
        rank_by_year[y] = {d: r for d, r in full_rank.items() if ys <= d <= ye}

    # ---- 连续重训净值（跨年切换配置）
    switch_rank: dict[pd.Timestamp, list[str]] = {}
    for y, ranks in rank_by_year.items():
        switch_rank.update(ranks)
    retrain_mkt = market_with_rankings(base_mkt, switch_rank)
    topn_by_year = {int(r["plan"]["test_year"]): int(r.get("top_n", BASELINE_TOP_N))
                    for r in per_window if not r.get("error")}
    # 每年单独一段，用当年 top_n；再把净值按年拼接（切换当天的换手不重复计）
    curves: list[float] = []
    curve_dates: list[pd.Timestamp] = []
    year_turns: dict[int, float] = {}
    running = 1.0
    for y in sorted(rank_by_year):
        ys, ye = pd.Timestamp(f"{y}-01-01"), min(pd.Timestamp(f"{y}-12-31"), pd.Timestamp(data_end))
        lo, hi = index_at_or_after(base_mkt.dates, ys), index_after(base_mkt.dates, ye)
        seg = slice_market(retrain_mkt, lo, hi)
        t_seg: list[float] = []
        curve = nav_on(seg, topn_by_year.get(y, BASELINE_TOP_N), cost_bp, t_seg)["curve"]
        curves.extend([running * float(c) for c in curve])
        curve_dates.extend(list(seg.dates))
        running = curves[-1]
        year_turns[y] = round(float(sum(t_seg)), 4)
    retrain_curve = curves

    # ---- 静态对照（生产 8 条通过因子、等权、top30）
    base_scores = composite_scores(factor_df[[str(i["id"]) for i in passing]],
                                   {str(i["id"]): 1.0 / len(passing) for i in passing},
                                   {str(i["id"]): int(i.get("direction") or 1) for i in passing})
    base_rank = rankings_from_scores(base_scores, base_mkt.dates)
    base_mkt2 = market_with_rankings(base_mkt, base_rank)
    base_curve: list[float] = []
    base_year_turns: dict[int, float] = {}
    running = 1.0
    for y in sorted(rank_by_year):
        ys, ye = pd.Timestamp(f"{y}-01-01"), min(pd.Timestamp(f"{y}-12-31"), pd.Timestamp(data_end))
        lo = next(i for i, d in enumerate(base_mkt.dates) if d >= ys)
        hi = next((i for i, d in enumerate(base_mkt.dates) if d > ye), len(base_mkt.dates))
        seg = slice_market(base_mkt2, lo, hi)
        t_seg = []
        curve = nav_on(seg, BASELINE_TOP_N, cost_bp, t_seg)["curve"]
        base_curve.extend([running * float(c) for c in curve])
        running = base_curve[-1]
        base_year_turns[y] = round(float(sum(t_seg)), 4)

    # ---- 逐年对照
    panel_inside = raw[raw["date"] >= test_lo].copy()
    panel_inside["factor"] = 0.0
    n_codes_span = int(panel_inside["code"].nunique())
    bench = bench_curve(panel_inside, n_codes_span, cost_bp)
    rows: list[dict[str, Any]] = []
    for y in sorted(rank_by_year):
        lo = index_at_or_after(curve_dates, f"{y}-01-01")
        hi = index_after(curve_dates, f"{y}-12-31")
        r_rt = segment_return(retrain_curve, lo, hi)
        r_bs = segment_return(base_curve, lo, hi)
        r_bm = segment_return(bench, lo, min(hi, len(bench)))
        rows.append({"year": y,
                     "retrain_return": r_rt, "static_return": r_bs, "bench_return": r_bm,
                     "retrain_excess": None if (r_rt is None or r_bm is None) else r_rt - r_bm,
                     "static_excess": None if (r_bs is None or r_bm is None) else r_bs - r_bm,
                     "retrain_turnover": year_turns.get(y), "static_turnover": base_year_turns.get(y),
                     "overlaps_oos": overlaps_oos(y)})

    # ---- 漂移指标
    drift: list[dict[str, Any]] = []
    prev: dict[str, Any] | None = None
    for rec in per_window:
        if rec.get("error"):
            continue
        cur = {"year": int(rec["plan"]["test_year"]),
               "ids": [str(f["id"]) for f in rec["selection"]["factors"]],
               "weights": rec["weights"], "top_n": rec.get("top_n")}
        if prev is not None:
            drift.append({"from": prev["year"], "to": cur["year"],
                          "jaccard": jaccard(prev["ids"], cur["ids"]),
                          "weight_l1": weight_l1(prev["weights"], cur["weights"]),
                          "entered": len(set(cur["ids"]) - set(prev["ids"])),
                          "left": len(set(prev["ids"]) - set(cur["ids"])),
                          "top_n_change": cur["top_n"] - prev["top_n"]})
        prev = cur

    total_stats = cc.nav_metrics(retrain_curve)
    base_stats = cc.nav_metrics(base_curve)
    def _alpha(curve: Sequence[float], dates: Sequence[pd.Timestamp]) -> dict[str, Any]:
        """曲线/基准/日期先截到最短公共长度再算 alpha——三者本该等长，
        不等长时宁可截断也不硬拼（本脚本早期版本就是在长度差 1 上崩过）。"""
        n = min(len(curve), len(bench), len(dates))
        if n < 2:
            return {}
        return hb.alpha_of(list(curve)[:n], list(bench)[:n], list(dates)[:n])[0]

    alpha_stats = _alpha(retrain_curve, curve_dates)
    base_alpha_stats = _alpha(base_curve, curve_dates)
    length_note = {"retrain_curve_days": len(retrain_curve),
                   "static_curve_days": len(base_curve),
                   "bench_days": len(bench), "date_days": len(curve_dates)}

    return {
        "meta": {"generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                 "span": list(TEST_SPAN), "data_start": data_start, "data_end": data_end,
                 "cost_bp": cost_bp, "weight_mode": weight_mode,
                 "n_candidates": len(items), "n_passing": len(passing),
                 "train_years": TRAIN_YEARS, "horizon": HORIZON,
                 "ic_min_abs": IC_MIN_ABS, "ic_t_min": IC_T_MIN,
                 "promotion_allowed": False, "lengths": length_note},
        "windows": per_window,
        "drift": drift,
        "yearly": rows,
        "totals": {"retrain_alpha_annual": alpha_stats.get("alpha_annual"),
                   "retrain_t": alpha_stats.get("t_stat"),
                   "static_alpha_annual": base_alpha_stats.get("alpha_annual"),
                   "static_t": base_alpha_stats.get("t_stat"),
                   "retrain_max_dd": total_stats.get("max_dd"),
                   "static_max_dd": base_stats.get("max_dd"),
                   "retrain_turnover": round(float(sum(year_turns.values())), 4),
                   "static_turnover": round(float(sum(base_year_turns.values())), 4)},
        "verdict": verdict(per_window, drift, rows),
    }


def verdict(windows: Sequence[Mapping[str, Any]], drift: Sequence[Mapping[str, Any]],
            rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """事先写死判据：只看漂移幅度与重训是否优于静态，不写成可盈利。"""
    jac = [d["jaccard"] for d in drift if d["jaccard"] is not None]
    l1 = [d["weight_l1"] for d in drift if d["weight_l1"] is not None]
    n_sw = [d["entered"] for d in drift]
    mean_jac = float(np.mean(jac)) if jac else None
    mean_l1 = float(np.mean(l1)) if l1 else None
    diffs = [r["retrain_excess"] - r["static_excess"] for r in rows
             if r["retrain_excess"] is not None and r["static_excess"] is not None]
    win = sum(1 for d in diffs if d > 0)
    relight = (f"相邻窗平均 Jaccard {mean_jac:.2f}、权重 L1 {mean_l1:.2f}、"
               f"平均换掉 {float(np.mean(n_sw)):.1f} 个因子" if (mean_jac is not None and l1)
               else "漂移无法计算（窗口不足）")
    txt = (f"{len(windows)} 窗：{relight}；重训在 {win}/{len(diffs)} 个测试年跑赢静态口径。")
    return {"code": "drift_observation_only", "text": txt,
            "mean_jaccard": mean_jac, "mean_weight_l1": mean_l1,
            "retrain_wins": win, "n_years": len(diffs)}


# ---------------------------------------------------------------- 渲染
def _pct(v: Any, digits: int = 2) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "—"
    return f"{float(v) * 100:+.{digits}f}%"


def render(payload: Mapping[str, Any]) -> str:
    meta = payload["meta"]
    lines: list[str] = []
    lines.append("# 滚动重训漂移观测：3 年训练 / 1 年测试（q-415）")
    lines.append("")
    lines.append(f"生成 {meta['generated_at']}｜测试段 {meta['span'][0]}~{meta['span'][1]}"
                 f"｜数据 {meta['data_start']}~{meta['data_end']}"
                 f"｜候选 {meta['n_candidates']} 条（通过 {meta['n_passing']} 条）"
                 f"｜成本 {meta['cost_bp']}bp｜权重 {meta['weight_mode']}")
    lines.append("")
    lines.append("## 一句话")
    lines.append("")
    lines.append(payload["verdict"]["text"])
    lines.append("")
    lines.append("## 逐窗重训结果")
    lines.append("")
    lines.append("| 测试年 | 训练段 | IC 采样日 | 入选因子 | 权重（IC 归一） | top_n | 训练段超额 | 与池 OOS 重叠 |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for rec in payload["windows"]:
        if rec.get("error"):
            lines.append(f"| {rec['plan']['test_year']} | {rec['plan']['train_start']}~"
                         f"{rec['plan']['train_end']} | — | 窗口不足 | — | — | — | — |")
            continue
        sel = rec["selection"]
        ids = "、".join(f"{f['id']}({f['mean_ic']:+.3f})" for f in sel["factors"])
        wts = "、".join(f"{k.split('_')[0]}…{v*100:.0f}%" for k, v in rec["weights"].items())
        gap = rec["gap"]
        lines.append(f"| {rec['plan']['test_year']} | {gap['train_effective'][0]}~{gap['train_effective'][1]}"
                     f" | {rec['n_ic_dates']} | {len(sel['factors'])} 个（门槛过 "
                     f"{sel['n_passed']}/{sel['n_candidates']}{'，回落' if sel['fallback'] else ''}）"
                     f" | {wts} | {rec.get('top_n')} | {_pct(rec.get('train_excess'))}"
                     f" | {'是（带前视偏差）' if rec.get('overlaps_oos') else '否'} |")
    lines.append("")
    lines.append("### 入选因子明细")
    lines.append("")
    for rec in payload["windows"]:
        if rec.get("error"):
            continue
        lines.append(f"- **{rec['plan']['test_year']}**：")
        for f in rec["selection"]["factors"]:
            lines.append(f"  - `{f['id']}`　mean IC {f['mean_ic']:+.4f}　t {f['t']:+.2f}"
                         f"　方向 {f['direction']:+d}　权重 {rec['weights'][f['id']]*100:.1f}%")
    lines.append("")
    lines.append("## 漂移幅度（相邻两窗）")
    lines.append("")
    lines.append("| 从 → 到 | 因子集合 Jaccard | 权重 L1 | 新增 | 退出 | top_n 变化 |")
    lines.append("|---|---|---|---|---|---|")
    for d in payload["drift"]:
        jac = "—" if d["jaccard"] is None else f"{d['jaccard']:.2f}"
        l1 = "—" if d["weight_l1"] is None else f"{d['weight_l1']:.3f}"
        lines.append(f"| {d['from']} → {d['to']} | {jac} | {l1} | {d['entered']} | {d['left']} "
                     f"| {d['top_n_change']:+d} |")
    lines.append("")
    lines.append("## 逐年业绩：重训 vs 静态口径（同成本、同基准）")
    lines.append("")
    lines.append("| 年 | 重训收益 | 静态收益 | 基准收益 | 重训超额 | 静态超额 | 重训换手 | 静态换手 |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for r in payload["yearly"]:
        lines.append(f"| {r['year']}{'*' if r['overlaps_oos'] else ''} | {_pct(r['retrain_return'])} "
                     f"| {_pct(r['static_return'])} | {_pct(r['bench_return'])} "
                     f"| {_pct(r['retrain_excess'])} | {_pct(r['static_excess'])} "
                     f"| {r['retrain_turnover']} | {r['static_turnover']} |")
    lines.append("")
    t = payload["totals"]
    lines.append(f"全段：重训年化超额 {_pct(t['retrain_alpha_annual'])}（t {t['retrain_t']}，"
                 f"回撤 {_pct(t['retrain_max_dd'])}，换手 {t['retrain_turnover']}）；"
                 f"静态 {_pct(t['static_alpha_annual'])}（t {t['static_t']}，"
                 f"回撤 {_pct(t['static_max_dd'])}，换手 {t['static_turnover']}）。")
    lines.append("")
    lines.append("## 读法 / 边界")
    lines.append("")
    lines.append("- 训练段只用 IC 与训练段净超额定「因子集合 / 权重 / top_n」，测试段整年冻结该配置；"
                 "跨年切换的换手记在切换当年，所以「重训换手」天然包含漂移代价。")
    lines.append("- 候选池 26 条本身是 2025-07~2026-12 OOS 段筛过的（带 `*` 的年份与 OOS 重叠），"
                 "这几年的「重训跑赢/跑输」不能当独立验证；只有 2023、2024 两年是完全样本内-外部切分。")
    lines.append("- IC 采用每月首个交易日采样（互不重叠的 21 日前向窗口），避免重叠样本把 t 吹大；"
                 "门槛 |mean IC| ≥ 0.02、|t| ≥ 1.0 事先写死，不按结果回调。")
    lines.append("- top_n 在训练段按 16bp 净超额选，扫描区间 20/30/40；2026 为不完整年，"
                 "其训练段与测试段都短于整年。")
    lines.append("- `promotion_allowed=false`：样本内工程观测，不改任何生产参数、不碰 `strategy/`。")
    lines.append("")
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    ap_ = argparse.ArgumentParser(description="滚动重训漂移观测（q-415）")
    ap_.add_argument("--data-dir", default=str(PROJECT_ROOT / "data"))
    ap_.add_argument("--years", default="2023,2024,2025,2026")
    ap_.add_argument("--weight-mode", default="ic", choices=("ic", "equal"))
    ap_.add_argument("--cost-bp", type=float, default=PRIMARY_COST)
    ap_.add_argument("--out", default=str(DEFAULT_MD))
    ap_.add_argument("--json-out", default=str(DEFAULT_JSON))
    args = ap_.parse_args(argv)
    years = [int(x) for x in str(args.years).split(",") if x.strip()]
    payload = run(args.data_dir, years, args.weight_mode, args.cost_bp)
    Path(args.out).write_text(render(payload), encoding="utf-8")
    Path(args.json_out).write_text(json.dumps(payload, ensure_ascii=False, indent=2,
                                              default=str), encoding="utf-8")
    print(payload["verdict"]["text"])
    print(f"报告：{args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
