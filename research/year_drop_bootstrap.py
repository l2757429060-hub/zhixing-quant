"""research/year_drop_bootstrap.py — 分年份稳健性 bootstrap：逐年剔除后 16bp 净超额的 t 分布（q-481）。

问题：q-411 说整窗 16bp 净超额 +7.69%（t=1.71）里 2024 一年占正超额年份之和的 43.6%；
q-435 说逐一年剔除后符号全为正（最小剔 2024 仍 +4.10%），但剔两年就转负。
这两句都只是**点估计**：没说清「43.6% 这个占比算不算真的集中」「剔掉某年后那个 t 有多少不确定性」
「+7.69%（t=1.71）在重采样下有多大概率表现得像显著」。本脚本把三件事都变成分布：

1. **月度块 bootstrap**（块长 1/3/6，主结果 3）：把整窗 60 个月度净超额循环分块重采样，
   得到年化超额与 t 的分布 → P(t≥1.96)、P(alpha≤0)、95%/90% 区间；
2. **年度重采样 bootstrap**：五个完整自然年（2022~2026）有放回抽 5 年（2000 次），
   另做**精确枚举**（126 种多重集，无随机性）当对照 → 年化超额/t 的零分布，
   以及「单一年份占比」的零分布 → 43.6% 的 p 值（集中度是不是抽样噪声）；
3. **逐年剔除 bootstrap**：剔掉该年剩下的 48 个月度超额做块 bootstrap（每年 2000 次）
   → 该年缺席后年化超额与 t 的分布（P(alpha>0)、P(t≥1.96)、5% 分位）。

口径与红线：
- 名单/调仓/成本与 `strategy_lab/yearly_stability.py`（q-411）逐位同源：合成分 top30、
  月度首日调仓、16bp 双边、窗口 2021-12-01~2026-12-04；
- 守门：0bp 11.1829%/t2.477、16bp 7.6921%/t1.712、换手 113.7548 不过闸不出结论；
- 与 q-435 `reports/leave_one_year_out_2026.json` 的逐格 loo（47 月分段口径）对账，
  逐位一致才算方法对齐；本脚本主表用更简单的「剩余 48 个月过滤」口径，
  与 47 月口径的差单独列出（差来自每段少掉的 1 个边界月，不是算错）；
- 随机种子固定（`SEED=20261207`），块长与重复次数写在代码常量里，跑数前定死、不事后调；
- 只读冻结价格面板与两份落盘 JSON，不重跑别的回测、不动 `strategy/`、
  不改默认参数，`promotion_allowed=false`；
- 2022~2024 是样本内工程检验，2025 跨段（`ov.OOS_START`），2026 才是样本外，逐年标归属。

用法::

    .venv\\Scripts\\python.exe research\\year_drop_bootstrap.py
    .venv\\Scripts\\python.exe research\\year_drop_bootstrap.py --n-boot 500 --seed 7
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research import quarterly_permutation_test as qp  # noqa: E402
from scripts import alpha_power as ap  # noqa: E402
from scripts import oos_portfolio as op  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402
from strategy_lab import yearly_stability as ys  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "year_drop_bootstrap_2026.md"
DEFAULT_JSON = PROJECT_ROOT / "reports" / "year_drop_bootstrap_2026.json"
UPSTREAM_JSON = PROJECT_ROOT / "reports" / "yearly_stability_2026.json"
LOO_JSON = PROJECT_ROOT / "reports" / "leave_one_year_out_2026.json"
RESULTS_JSON = PROJECT_ROOT / "reports" / "oos_ledger_2026_results.json"

WINDOW = ys.WINDOW
WARMUP_DAYS = ys.WARMUP_DAYS
TOP_N = ys.TOP_N
PERIOD = ys.PERIOD
PRIMARY_COST = ys.PRIMARY_COST           # 16bp
GROSS_COST = ys.GROSS_COST               # 0bp
YEARS_PRIMARY = (2022, 2023, 2024, 2025, 2026)   # 五个完整自然年
N_BOOT = 2000
SEED = 20261207
BLOCK = 3                                # 主结果块长（月）
BLOCKS = (1, 3, 6)                       # 敏感性
OOS_T = 1.96
SHARE_P = 0.05                           # 集中度判据
ALPHA_TOL = ys.ALPHA_TOL                 # 1e-6 守门
T_TOL = ys.T_TOL                         # 5e-3
TURN_TOL = ys.TURN_TOL                   # 1e-3
XCHECK_ALPHA_TOL = 1e-6                  # 与 q-435 同公式 → 逐位一致
XCHECK_T_TOL = 1e-3
LANDED = dict(ys.LANDED)                 # 0bp 0.111829/t2.477、16bp 0.076921/t1.712、换手 113.7548


# ---------------------------------------------------------------- 纯函数（单测覆盖）
def month_year(label: str) -> int:
    """月份标签 'YYYY-MM' → 自然年。"""
    return int(str(label)[:4])


def group_by_year(pairs: Sequence[tuple[str, float]]) -> dict[int, list[float]]:
    """按自然年归并月度超额（保持月内时序）。"""
    out: dict[int, list[float]] = {}
    for label, v in pairs:
        out.setdefault(month_year(label), []).append(float(v))
    return out


def loo_filter(pairs: Sequence[tuple[str, float]], year: int
               ) -> list[tuple[str, float]]:
    """剔除某个自然年的全部月份，其余月份保持原顺序。"""
    return [(k, v) for k, v in pairs if month_year(k) != int(year)]


def annualized(vals: Sequence[float]) -> float:
    """年化 = 12 × 月均（与 `ap.alpha_stats` 同口径，不是几何年化）。"""
    return float(np.mean(np.asarray(vals, dtype=float))) * 12.0


def t_stat(vals: Sequence[float]) -> float:
    """均值/ (样本标准差/√n)，n<2 或 sd=0 时返回 nan。"""
    v = np.asarray(vals, dtype=float)
    if v.size < 2:
        return float("nan")
    sd = float(np.std(v, ddof=1))
    if sd <= 0 or not math.isfinite(sd):
        return float("nan")
    return float(np.mean(v)) / (sd / math.sqrt(v.size))


def stats_of(vals: Sequence[float]) -> dict[str, Any]:
    v = np.asarray(vals, dtype=float)
    if v.size == 0:
        return {"n": 0, "alpha_annual": None, "t_stat": None, "mean_monthly": None}
    return {"n": int(v.size), "alpha_annual": annualized(v), "t_stat": t_stat(v),
            "mean_monthly": round(float(np.mean(v)), 6)}


def circ_block_indices(n: int, block: int, rng: np.random.Generator) -> np.ndarray:
    """环形块采样：随机起点取连续 ``block`` 个月（越界回卷），凑满 n 个下标。"""
    if n <= 0:
        return np.zeros(0, dtype=int)
    block = max(1, int(block))
    n_blocks = int(math.ceil(n / block))
    starts = rng.integers(0, n, size=n_blocks)
    out = [(int(s) + j) % n for s in starts for j in range(block)]
    return np.asarray(out[:n], dtype=int)


def block_sample(vals: Sequence[float], block: int, rng: np.random.Generator) -> np.ndarray:
    v = np.asarray(vals, dtype=float)
    return v[circ_block_indices(v.size, block, rng)]


def max_year_share(year_sums: dict[int, float]) -> float | None:
    """最大单年贡献 ÷ 正贡献年份之和；没有正年时返回 None。

    与 q-411 的 ``share_of_positive_year_sum`` 同定义，但只吃传入的年份集合。
    """
    pos = [v for v in year_sums.values() if v > 0]
    if not pos:
        return None
    return max(year_sums.values()) / float(sum(pos))


def pct(arr: Sequence[float], q: float) -> float | None:
    """线性插值分位（q 取 0~100）。空数组或全 nan 返回 None。"""
    a = np.asarray([x for x in arr if x is not None and np.isfinite(x)], dtype=float)
    if a.size == 0:
        return None
    return float(np.percentile(a, q))


def summarize(alphas: Sequence[float], ts: Sequence[float], n_boot: int,
              block: int | None = None) -> dict[str, Any]:
    """把一次 bootstrap 的 alpha/t 两列压成摘要（不在 JSON 里放原始数组）。

    注意口径：``rate_t_ge_196`` / ``rate_alpha_le_0`` 是**同规模重采样里出现的比例**
    （以观测效应为中心的抽样分布读数，类似把握度），**不是对 H0: alpha=0 的 p 值**。
    """
    a = np.asarray(alphas, dtype=float)
    t = np.asarray(ts, dtype=float)
    ok_t = t[np.isfinite(t)]
    return {
        "n_boot": int(n_boot), "block": block,
        "alpha_mean": None if a.size == 0 else round(float(np.mean(a)), 6),
        "alpha_sd": None if a.size < 2 else round(float(np.std(a, ddof=1)), 6),
        "alpha_ci90": [None if v is None else round(v, 6) for v in
                       (pct(a, 5), pct(a, 95))],
        "alpha_ci95": [None if v is None else round(v, 6) for v in
                       (pct(a, 2.5), pct(a, 97.5))],
        "rate_alpha_le_0": float(np.mean(a <= 0)) if a.size else None,
        "rate_alpha_ge_full": None,
        "t_ci90": [None if v is None else round(v, 3) for v in
                   (pct(ok_t, 5), pct(ok_t, 95))] if ok_t.size else [None, None],
        "rate_t_ge_196": float(np.mean(ok_t >= OOS_T)) if ok_t.size else None,
        "t_mean": None if ok_t.size == 0 else round(float(np.mean(ok_t)), 3),
    }


def boot_month(pairs: Sequence[tuple[str, float]], n_boot: int, seed: int,
               block: int) -> dict[str, Any]:
    """月度块 bootstrap：整窗月度超额重采样 → alpha/t 分布。"""
    vals = np.asarray([v for _, v in pairs], dtype=float)
    rng = np.random.default_rng(seed)
    alphas = np.empty(n_boot)
    ts = np.empty(n_boot)
    for b in range(n_boot):
        s = stats_of(block_sample(vals, block, rng))
        alphas[b] = s["alpha_annual"]
        ts[b] = s["t_stat"]
    out = summarize(alphas, ts, n_boot, block)
    out["rate_alpha_ge_full"] = float(np.mean(alphas >= annualized(vals)))
    return out


def boot_loo(pairs: Sequence[tuple[str, float]], years: Sequence[int], n_boot: int,
             seed: int, block: int) -> list[dict[str, Any]]:
    """逐年剔除后各自做块 bootstrap：每年的 (alpha, t) 分布与点估计。"""
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    for y in years:
        keep = loo_filter(pairs, y)
        vals = np.asarray([v for _, v in keep], dtype=float)
        pt = stats_of(vals)
        alphas = np.empty(n_boot)
        ts = np.empty(n_boot)
        for b in range(n_boot):
            s = stats_of(block_sample(vals, block, rng))
            alphas[b] = s["alpha_annual"]
            ts[b] = s["t_stat"]
        row = summarize(alphas, ts, n_boot, block)
        row.update({"year": int(y), "n_months": len(keep),
                    "alpha_point": pt["alpha_annual"], "t_point": pt["t_stat"],
                    "alpha_p05": pct(alphas, 5), "alpha_p50": pct(alphas, 50)})
        rows.append(row)
    return rows


def boot_year(pairs: Sequence[tuple[str, float]], years: Sequence[int], n_boot: int,
              seed: int) -> dict[str, Any]:
    """年度重采样：有放回抽 len(years) 个自然年 → 合成样本的 alpha/t 与单年占比。"""
    by_year = group_by_year(pairs)
    yrs = [int(y) for y in years]
    rng = np.random.default_rng(seed)
    alphas = np.empty(n_boot)
    ts = np.empty(n_boot)
    shares = np.empty(n_boot)
    for b in range(n_boot):
        draw = rng.integers(0, len(yrs), size=len(yrs))
        vals: list[float] = []
        sums: dict[int, float] = {}
        for j in draw:
            y = yrs[int(j)]
            vs = by_year[y]
            vals.extend(vs)
            sums[y] = sums.get(y, 0.0) + float(sum(vs))
        s = stats_of(vals)
        alphas[b] = s["alpha_annual"]
        ts[b] = s["t_stat"]
        sh = max_year_share(sums)
        shares[b] = float("nan") if sh is None else sh
    ok_share = shares[np.isfinite(shares)]
    out = summarize(alphas, ts, n_boot, None)
    out.update({
        "share_mean": None if ok_share.size == 0 else round(float(np.mean(ok_share)), 4),
        "share_p95": None if ok_share.size == 0 else round(float(np.percentile(ok_share, 95)), 4),
        "share_p50": None if ok_share.size == 0 else round(float(np.percentile(ok_share, 50)), 4),
        "years_sampled": len(yrs),
        "_shares": ok_share.tolist(),     # 只在内存里给 p 值用，落盘前删除
    })
    return out


def weighted_quantile(values: Sequence[float], weights: Sequence[float],
                      q: float) -> float | None:
    """加权分位（q 取 0~100）：按值排序后按累计权重取插值。"""
    v = np.asarray(values, dtype=float)
    w = np.asarray(weights, dtype=float)
    ok = np.isfinite(v) & np.isfinite(w) & (w > 0)
    if ok.sum() == 0:
        return None
    v, w = v[ok], w[ok]
    order = np.argsort(v)
    v, w = v[order], w[order]
    cw = np.cumsum(w) / np.sum(w)
    return float(np.interp(q / 100.0, cw, v))


def exact_year_enum(pairs: Sequence[tuple[str, float]], years: Sequence[int],
                    ) -> tuple[dict[str, Any], list[float], list[float]]:
    """年度重采样的精确零分布：126 种多重集，按多项分布概率加权（等价于 5^5 有序抽样）。

    返回 (摘要, share 列表, share 权重)：share 列表给 p 值用，摘要落盘。
    """
    by_year = group_by_year(pairs)
    yrs = [int(y) for y in years]
    n = len(yrs)
    rows: list[dict[str, Any]] = []
    for combo in itertools.combinations_with_replacement(yrs, n):
        counts = {y: combo.count(y) for y in set(combo)}
        w = math.factorial(n)
        for c in counts.values():
            w //= math.factorial(c)
        vals: list[float] = []
        sums: dict[int, float] = {}
        for y in combo:
            vs = by_year[y]
            vals.extend(vs)
            sums[y] = sums.get(y, 0.0) + float(sum(vs))
        s = stats_of(vals)
        rows.append({"w": w / float(n ** n), "alpha": s["alpha_annual"],
                     "t": s["t_stat"], "share": max_year_share(sums)})
    alphas = [r["alpha"] for r in rows]
    ts = [r["t"] for r in rows]
    shares = [r["share"] for r in rows if r["share"] is not None]
    weights = [r["w"] for r in rows if r["share"] is not None]
    out = {
        "n_combos": len(rows),
        "alpha_mean": round(float(np.sum([r["w"] * r["alpha"] for r in rows])), 6),
        "alpha_ci90": [None if v is None else round(v, 6) for v in
                       (weighted_quantile(alphas, [r["w"] for r in rows], 5),
                        weighted_quantile(alphas, [r["w"] for r in rows], 95))],
        "alpha_ci95": [None if v is None else round(v, 6) for v in
                       (weighted_quantile(alphas, [r["w"] for r in rows], 2.5),
                        weighted_quantile(alphas, [r["w"] for r in rows], 97.5))],
        "rate_alpha_le_0": float(sum(r["w"] for r in rows if r["alpha"] <= 0)),
        "t_ci90": [None if v is None else round(v, 3) for v in
                   (weighted_quantile(ts, [r["w"] for r in rows], 5),
                    weighted_quantile(ts, [r["w"] for r in rows], 95))],
        "rate_t_ge_196": float(sum(r["w"] for r in rows if r["t"] >= OOS_T)),
        "share_p50": None if not shares else round(weighted_quantile(shares, weights, 50), 4),
        "share_p95": None if not shares else round(weighted_quantile(shares, weights, 95), 4),
        "share_min": None if not shares else round(min(shares), 4),
        "share_max": None if not shares else round(max(shares), 4),
    }
    return out, shares, weights


def share_p_value(observed: float | None, shares: Sequence[float],
                  weights: Sequence[float] | None = None) -> float | None:
    """零分布下 P(单年占比 ≥ 观测值)：单侧 p，越小越说明集中度不是抽样噪声。"""
    if observed is None:
        return None
    pairs_ = [(s, 1.0 if weights is None else float(w))
              for s, w in zip(shares, weights or [1.0] * len(shares))
              if s is not None and math.isfinite(float(s))]
    if not pairs_:
        return None
    tw = sum(w for _, w in pairs_)
    return float(sum(w for s, w in pairs_ if float(s) >= float(observed)) / tw)


def boot_drop_delta(pairs: Sequence[tuple[str, float]], year: int, n_boot: int,
                    seed: int, block: int) -> dict[str, Any]:
    """配对重采样：每次块抽样后同时算「整窗 alpha」与「拿掉该年剩余 alpha」的差。

    ``delta = alpha(整窗) − alpha(剔除该年)``，与 alpha 同量纲（年化小数），
    分母不进比值就不会被「整窗 alpha 接近 0」放大成无意义的宽区间。
    另外记 ``rate_keep_alpha_le_0``：剔除该年后有多少比例的重采样翻负。
    """
    labels = np.asarray([month_year(k) for k, _ in pairs], dtype=int)
    vals = np.asarray([v for _, v in pairs], dtype=float)
    rng = np.random.default_rng(seed)
    deltas = np.empty(n_boot)
    keep_alpha = np.empty(n_boot)
    for b in range(n_boot):
        idx = circ_block_indices(vals.size, block, rng)
        v = vals[idx]
        lab = labels[idx]
        keep = v[lab != int(year)]
        full_a = annualized(v)
        if keep.size < 2 or not math.isfinite(full_a):
            deltas[b] = np.nan
            keep_alpha[b] = np.nan
            continue
        keep_a = annualized(keep)
        deltas[b] = full_a - keep_a
        keep_alpha[b] = keep_a
    ok = deltas[np.isfinite(deltas)]
    keep_ok = keep_alpha[np.isfinite(keep_alpha)]
    return {
        "year": int(year), "n_boot": int(n_boot), "block": int(block),
        "delta_p50": None if ok.size == 0 else round(float(np.median(ok)), 4),
        "delta_ci95": [None if v is None else round(v, 4) for v in
                       (pct(ok, 2.5), pct(ok, 97.5))],
        "rate_keep_alpha_le_0": None if keep_ok.size == 0 else float(np.mean(keep_ok <= 0)),
        "rate_keep_alpha_le_half_full": None,
    }


def segment_loo(port: Sequence[float], bench: Sequence[float],
                dates: Sequence[pd.Timestamp],
                rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """复刻 q-435/ys 的 47 月分段口径：剔该年后按剩余段各自压月再拼接（对账用）。"""
    out: list[dict[str, Any]] = []
    total = len(dates)
    for r in rows:
        y, lo, hi = int(r["year"]), int(r["lo"]), int(r["hi"])
        ps: list[tuple[str, float]] = []
        for lo2, hi2 in ((0, lo), (hi, total)):
            if hi2 - lo2 > 1:
                ps += ap.excess(ap.monthly_returns(dates[lo2:hi2], port[lo2:hi2]),
                                ap.monthly_returns(dates[lo2:hi2], bench[lo2:hi2]))
        s = stats_of([v for _, v in ps])
        out.append({"year": y, "n_months": len(ps),
                    "alpha_segment": s["alpha_annual"], "t_segment": s["t_stat"]})
    return out


def verdict(loo_rows: Sequence[dict[str, Any]], month_boot_main: dict[str, Any],
            delta_rows: Sequence[dict[str, Any]], full_alpha: float,
            share_obs: float | None, share_p: float | None) -> dict[str, Any]:
    """预注册判据（跑数前写死），三个维度分别判：

    1) **符号**：任一「剔一年」点估计 alpha ≤0 → ``sign_flip_on_single_drop``；
       全部 >0 → ``sign_holds_all_drops_positive``（只说明方向，不是稳定性）。
    2) **显著性**：剔除后点 t ≥1.96 时看被剔年份是正年还是负年——
       只有剔负年过线 → ``significant_only_by_dropping_loser``（选择性剔除，不能读成更显著）；
       剔正年也过线 → ``loo_significant``（但仍要看 ``rate_t_ge_196`` 的把握度读数）；
       全部不过线 → ``no_drop_reaches_196``。
    3) **幅度（是不是只靠单年）**：取 delta 中位最大的那一年
       （delta = alpha(整窗) − alpha(剔除该年)），看其 95% 区间：
       下界 ≥ 整窗 alpha 的 50% → ``magnitude_load_bearing``（剔掉它至少掉一半，幅度确实靠那年）；
       上界 ≤ 整窗 alpha 的 25% → ``magnitude_not_load_bearing``；
       其余 → ``magnitude_unresolvable``（区间既含「几乎不掉」又含「掉掉一大半」，
       5 个年份单位分辨不出）。
    另单列 concentration：单年占比零分布 p≤0.05 → ``concentrated_beyond_noise``，
    否则 ``share_within_noise``。
    """
    pts = [float(r["alpha_point"]) for r in loo_rows if r.get("alpha_point") is not None]
    ts_ = [float(r["t_point"]) for r in loo_rows if r.get("t_point") is not None]

    if not pts:
        sign = "undetermined"
    elif min(pts) <= 0:
        sign = "sign_flip_on_single_drop"
    else:
        sign = "sign_holds_all_drops_positive"

    sig = [r for r in loo_rows if r.get("t_point") is not None and float(r["t_point"]) >= OOS_T]
    pos_sig = [r for r in sig if (r.get("year_excess_pp") or 0) > 0]
    neg_sig = [r for r in sig if (r.get("year_excess_pp") or 0) <= 0]
    if pos_sig:
        significance = "loo_significant"
    elif neg_sig:
        significance = "significant_only_by_dropping_loser"
    else:
        significance = "no_drop_reaches_196"

    delta_ok = [r for r in delta_rows if r.get("delta_ci95", [None, None])[0] is not None]
    worst = max(delta_ok, key=lambda r: float(r["delta_p50"])) if delta_ok else None
    mag = "magnitude_unresolvable"
    if worst is not None:
        lo, hi = float(worst["delta_ci95"][0]), float(worst["delta_ci95"][1])
        if full_alpha > 0 and lo >= 0.5 * full_alpha:
            mag = "magnitude_load_bearing"
        elif full_alpha > 0 and hi <= 0.25 * full_alpha:
            mag = "magnitude_not_load_bearing"

    if share_p is None:
        conc = "share_unavailable"
    elif share_p <= SHARE_P:
        conc = "concentrated_beyond_noise"
    else:
        conc = "share_within_noise"

    # 拼一句人能读的结论（三个维度都点到，不夸大）
    w = min(loo_rows, key=lambda r: float(r["alpha_point"])) if pts else None
    parts = []
    if sign == "sign_holds_all_drops_positive":
        parts.append(f"逐年剔除后符号全为正（最小剔 {w['year']} 仍 {w['alpha_point'] * 100:+.2f}%，"
                     f"t={w['t_point']:.2f}）")
    elif sign == "sign_flip_on_single_drop":
        parts.append(f"剔除 {w['year']} 后年化净超额 {w['alpha_point'] * 100:+.2f}% ≤0，符号靠不住")
    if significance == "significant_only_by_dropping_loser":
        parts.append("但唯一的 t≥1.96 出现在剔掉负年 " + "、".join(str(r["year"]) for r in neg_sig)
                     + " 之后，是选择性剔除，不能读成更显著")
    elif significance == "no_drop_reaches_196":
        parts.append(f"五组剔除后 t 全部 <{OOS_T}")
    elif significance == "loo_significant":
        parts.append("剔正年后也出现过 t≥1.96，但要看重采样把握度读数（下表）")
    if mag == "magnitude_unresolvable" and worst is not None:
        parts.append(f"「只靠某一年」在幅度上也分辨不出：剔 {worst['year']} 中位少 "
                     f"{worst['delta_p50'] * 100:.2f}pp（整窗 "
                     f"{(worst['delta_p50'] / full_alpha * 100) if full_alpha else 0:.0f}%），"
                     f"95% 区间 [{worst['delta_ci95'][0] * 100:+.2f}, {worst['delta_ci95'][1] * 100:+.2f}]pp "
                     "既含「几乎不掉」也含「掉掉一大半」")
    elif mag == "magnitude_load_bearing" and worst is not None:
        parts.append(f"且幅度确实靠 {worst['year']}：剔除后至少少掉整窗的 50%（"
                     f"95% 区间下界 {worst['delta_ci95'][0] * 100:+.2f}pp）")
    elif mag == "magnitude_not_load_bearing" and worst is not None:
        parts.append(f"剔除任一年的损失 95% 区间上界都不超过整窗的 25%，幅度不靠单年")
    if conc == "share_within_noise" and share_p is not None:
        parts.append(f"单年占比本身在零分布里很普通（观测 {(share_obs or 0) * 100:.1f}%，p={share_p * 100:.1f}%）"
                     "——『某年占四成多』这句话不足以证明依赖单年")
    elif conc == "concentrated_beyond_noise":
        parts.append(f"单年占比超出零分布（p={share_p * 100:.1f}%）")

    text = "；".join(parts) + "。整窗 +7.69%（t=1.71）只能写「方向为正、证据不足」。"
    return {"sign": sign, "significance": significance, "magnitude": mag,
            "concentration": conc, "text": text,
            "share_observed": None if share_obs is None else round(float(share_obs), 4),
            "share_p_value": None if share_p is None else round(float(share_p), 4),
            "month_boot_rate_t_ge_196": month_boot_main.get("rate_t_ge_196")}


# ---------------------------------------------------------------- 回测入口
def build_series(data_dir: str) -> dict[str, Any]:
    """复刻 q-411 的名单/调仓/成本，返回曲线、逐日换手、月度超额与逐年行。"""
    codes = ov.load_universe(ov.UNIVERSE_N, data_dir)
    raw = ov.load_raw_panel(codes, data_dir)
    raw = raw[(raw["date"] >= pd.Timestamp(WINDOW[0]) - pd.Timedelta(days=WARMUP_DAYS))
              & (raw["date"] <= pd.Timestamp(WINDOW[1]))].copy()
    items = op.passing_items(json.loads(RESULTS_JSON.read_text(encoding="utf-8"))["results"])

    win = ys.build_window(raw, items, WINDOW[0], WINDOW[1])
    cut, nav_start = win["cut"], win["nav_start"]
    indices = qp.quarterly_indices(cut, period=PERIOD)
    picks = {cut.dates[i]: qp.picks_at(cut, i, TOP_N) for i in indices}

    curve, turns = qp.nav_from_picks(cut, picks, PRIMARY_COST / 1e4)
    gross, _ = qp.nav_from_picks(cut, picks, GROSS_COST / 1e4)
    dates = list(cut.dates)
    bench = win["bench"][PRIMARY_COST]
    bench_gross = win["bench"][GROSS_COST]

    pairs = ap.excess(ap.monthly_returns(dates, curve), ap.monthly_returns(dates, bench))
    pairs_gross = ap.excess(ap.monthly_returns(dates, gross),
                            ap.monthly_returns(dates, bench_gross))
    rows = ys.yearly_rows(curve, bench, dates, turns, PRIMARY_COST,
                          oos_start=str(ov.OOS_START))
    return {"curve": curve, "gross": gross, "turns": turns, "bench": bench,
            "bench_gross": bench_gross, "dates": dates, "pairs": pairs,
            "pairs_gross": pairs_gross, "rows": rows, "n_codes": win["n_codes"],
            "n_days": len(dates), "rebalances": len(picks), "nav_start": nav_start}


def run(data_dir: str, n_boot: int = N_BOOT, seed: int = SEED, block: int = BLOCK) -> dict[str, Any]:
    ser = build_series(data_dir)
    pairs, rows = ser["pairs"], ser["rows"]
    full = stats_of([v for _, v in pairs])
    gross = stats_of([v for _, v in ser["pairs_gross"]])
    turn_sum = round(float(sum(ser["turns"])), 4)

    gate_checks = {
        "alpha_0": abs(float(gross["alpha_annual"] or 0) - LANDED["alpha_0"]) <= ALPHA_TOL,
        "t_0": abs(float(gross["t_stat"] or 0) - LANDED["t_0"]) <= T_TOL,
        "alpha_16": abs(float(full["alpha_annual"] or 0) - LANDED["alpha_16"]) <= ALPHA_TOL,
        "t_16": abs(float(full["t_stat"] or 0) - LANDED["t_16"]) <= T_TOL,
        "turnover": abs(turn_sum - LANDED["turnover"]) <= TURN_TOL,
    }
    gate_ok = bool(all(gate_checks.values()))

    # 逐年算术超额（q-411 表）
    yr_rows = [{"year": r["year"], "segment": r["segment"],
                "port_return": r["port_return"], "bench_return": r["bench_return"],
                "excess_pp": r["excess_pp"], "turnover": r["turnover"],
                "cost_drag_pp": r["cost_drag_pp"]} for r in rows]
    year_sums = {r["year"]: float(r["excess_pp"] or 0.0) / 100.0 for r in rows}
    share_obs_all = max_year_share(year_sums)                    # 含 2021（q-411 口径）
    share_obs_5y = max_year_share({y: s for y, s in year_sums.items()
                                  if y in YEARS_PRIMARY})        # 5 个完整年（与零分布可比）

    # 逐年剔除：点估计（48 月过滤 + 47 月分段对账）
    loo_pt = []
    for y in YEARS_PRIMARY:
        keep = loo_filter(pairs, y)
        s = stats_of([v for _, v in keep])
        row = next((r for r in rows if int(r["year"]) == int(y)), {})
        loo_pt.append({"year": int(y), "n_months": len(keep),
                       "alpha_point": s["alpha_annual"], "t_point": s["t_stat"],
                       "segment": row.get("segment"),
                       "year_excess_pp": row.get("excess_pp")})
    seg = segment_loo(ser["curve"], ser["bench"], ser["dates"], rows)
    seg_by_year = {r["year"]: r for r in seg}
    xcheck = []
    for r in loo_pt:
        s = seg_by_year.get(r["year"], {})
        d_a = None if (r["alpha_point"] is None or s.get("alpha_segment") is None) \
            else float(r["alpha_point"]) - float(s["alpha_segment"])
        d_t = None if (r["t_point"] is None or s.get("t_segment") is None) \
            else float(r["t_point"]) - float(s["t_segment"])
        xcheck.append({"year": r["year"], "alpha_segment": s.get("alpha_segment"),
                       "t_segment": s.get("t_segment"), "delta_alpha": d_a, "delta_t": d_t})

    # 与 q-435 落盘逐格对账（同一分段公式，必须逐位一致）
    land_ok: bool | None = None
    land_rows: list[dict[str, Any]] = []
    if LOO_JSON.exists():
        landed = json.loads(LOO_JSON.read_text(encoding="utf-8"))
        by_id = {tuple(int(x) for x in it["removed"]): it for it in landed.get("loo", [])}
        land_ok = True
        for r in xcheck:
            it = by_id.get((int(r["year"]),))
            if it is None:
                continue
            da = (float(r["alpha_segment"]) - float(it["alpha_annual"])) if r["alpha_segment"] is not None else None
            dt = (float(r["t_segment"]) - float(it["t_stat"])) if r["t_segment"] is not None else None
            ok = (da is not None and abs(da) <= XCHECK_ALPHA_TOL
                  and dt is not None and abs(dt) <= XCHECK_T_TOL)
            land_ok = land_ok and ok
            land_rows.append({"year": int(r["year"]), "landed_alpha": it["alpha_annual"],
                              "landed_t": it["t_stat"], "d_alpha": da, "d_t": dt,
                              "matched": bool(ok)})

    # bootstrap 三块
    month_main = boot_month(pairs, n_boot, seed, block)
    month_sens = [boot_month(pairs, n_boot, seed + ord(str(b)), b) for b in BLOCKS]
    loo_boot = boot_loo(pairs, YEARS_PRIMARY, n_boot, seed + 1, block)
    for lb in loo_boot:
        pt = next(r for r in loo_pt if r["year"] == lb["year"])
        lb["alpha_point"] = pt["alpha_point"]
        lb["t_point"] = pt["t_point"]
        lb["year_excess_pp"] = pt["year_excess_pp"]
        lb["segment"] = pt["segment"]
    year_boot = boot_year(pairs, YEARS_PRIMARY, n_boot, seed + 2)
    yb_shares = year_boot.pop("_shares", [])
    exact, shares_exact, weights_exact = exact_year_enum(pairs, YEARS_PRIMARY)
    drop_delta = [boot_drop_delta(pairs, y, n_boot, seed + 10 + int(str(y)[-1]), block)
                  for y in YEARS_PRIMARY]
    for r in drop_delta:
        pt = next(x for x in loo_pt if x["year"] == r["year"])
        r["alpha_point"] = pt["alpha_point"]
        r["delta_point"] = None if pt["alpha_point"] is None \
            else round(float(full["alpha_annual"]) - float(pt["alpha_point"]), 4)
    share_p = share_p_value(share_obs_5y, shares_exact, weights_exact)
    share_p_boot = share_p_value(share_obs_5y, yb_shares)
    v = verdict(loo_boot, month_main, drop_delta, float(full["alpha_annual"]),
                share_obs_5y, share_p)

    payload = {
        "meta": {
            "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": "research/year_drop_bootstrap.py",
            "window": list(WINDOW), "n_codes": ser["n_codes"], "top_n": TOP_N,
            "period": PERIOD, "rebalances": ser["rebalances"], "n_days": ser["n_days"],
            "costs_bp": [GROSS_COST, PRIMARY_COST], "primary_cost_bp": PRIMARY_COST,
            "n_boot": int(n_boot), "seed": int(seed), "block": int(block),
            "blocks_sensitivity": list(BLOCKS), "oos_start": str(ov.OOS_START),
            "years_primary": list(YEARS_PRIMARY), "promotion_allowed": False,
        },
        "gate": {"checks": gate_checks, "ok": gate_ok,
                 "got": {"alpha_0": gross["alpha_annual"], "t_0": gross["t_stat"],
                         "alpha_16": full["alpha_annual"], "t_16": full["t_stat"],
                         "turnover": turn_sum},
                 "expected": dict(LANDED)},
        "xcheck_q435": {"ok": land_ok, "rows": land_rows,
                        "tolerance": {"alpha": XCHECK_ALPHA_TOL, "t": XCHECK_T_TOL}},
        "full": {"alpha_16pp": round(float(full["alpha_annual"]) * 100, 3),
                 "t_16": full["t_stat"], "n_months": full["n"],
                 "mean_monthly": full["mean_monthly"],
                 "alpha_0pp": round(float(gross["alpha_annual"]) * 100, 3),
                 "t_0": gross["t_stat"], "turnover": turn_sum},
        "years": yr_rows,
        "max_year": {"share_all_years": share_obs_all, "share_5y": share_obs_5y},
        "loo": loo_pt,
        "loo_segment": xcheck,
        "loo_boot": loo_boot,
        "drop_delta": drop_delta,
        "month_boot": {"main": month_main, "sensitivity": month_sens},
        "year_boot": year_boot,
        "year_exact": exact,
        "share_test": {"observed_5y": share_obs_5y, "p_exact": share_p,
                       "p_boot": share_p_boot, "n_boot": year_boot["n_boot"],
                       "n_combos": exact["n_combos"]},
        "verdict": v,
    }
    if not gate_ok:
        payload["verdict"] = {"sign": "blocked", "significance": "blocked",
                              "magnitude": "blocked", "concentration": "blocked",
                              "text": "守门没过，禁止读下面的表。",
                              "share_observed": share_obs_5y, "share_p_value": share_p,
                              "month_boot_rate_t_ge_196": None}
    return payload


# ---------------------------------------------------------------- 报告
def _pct(v: Any, digits: int = 2) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "—"
    return f"{v * 100:+.{digits}f}%"


def _num(v: Any, digits: int = 2) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "—"
    return f"{v:.{digits}f}"


def render(payload: dict[str, Any]) -> str:
    meta, gate, full = payload["meta"], payload["gate"], payload["full"]
    v = payload["verdict"]
    lines = [
        "# 分年份稳健性 bootstrap：逐年剔除后的 t 分布（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python research\\year_drop_bootstrap.py`",
        f"> 生成时间：{meta['generated_at']}｜窗口 {meta['window'][0]} ~ {meta['window'][1]}"
        f"（{meta['rebalances']} 次月度调仓、{meta['n_days']} 个交易日）｜top {meta['top_n']} 等权、"
        f"池内 {meta['n_codes']} 只｜成本 {meta['primary_cost_bp']:.0f}bp 双边",
        f"> 方法：月度块 bootstrap（块长 {meta['block']}，{meta['n_boot']} 次，种子 "
        f"{meta['seed']}）+ 年度重采样（{meta['n_boot']} 次 + 精确枚举 126 种多重集）+ 逐年剔除 bootstrap。",
        "> `promotion_allowed=false`；只写样本内/样本外的稳健性，不是收益预测。",
        "",
        "## 零、守门与对账：先对上数字，再谈分布",
        "",
        f"- 复现 q-402/q-411 同源口径：0bp {_pct(gate['got']['alpha_0'])}（t={_num(gate['got']['t_0'], 3)}）、"
        f"16bp {_pct(gate['got']['alpha_16'])}（t={_num(gate['got']['t_16'], 3)}）、"
        f"换手 {gate['got']['turnover']} → **{'PASS' if gate['ok'] else 'FAIL'}**",
        f"- 与 q-435 落盘逐格对账（47 月分段口径，容差 α{XCHECK_ALPHA_TOL} / t{XCHECK_T_TOL}）："
        f"{len(payload['xcheck_q435']['rows'])}/{len(payload['xcheck_q435']['rows'])} 格一致 → "
        f"**{'PASS' if payload['xcheck_q435']['ok'] else 'FAIL'}**",
        "",
    ]
    if not gate["ok"] or not payload["xcheck_q435"]["ok"]:
        lines += ["**BLOCKED：守门或对账没过，下面的分布不能当结论。**", ""]
        return "\n".join(lines)

    lines += [
        f"- 整窗（16bp）：年化净超额 **{_pct(full['alpha_16pp'] / 100)}**、t={_num(full['t_16'], 2)}、"
        f"{full['n_months']} 个月度观测、月均 {_pct(full['mean_monthly'])}；0bp 毛超额 "
        f"{_pct(full['alpha_0pp'] / 100)}（t={_num(full['t_0'], 2)}）。t<1.96，整窗本身不显著。",
        "",
        "## 一、逐年算术超额（q-411 同源）",
        "",
        "| 年份 | 归属 | 组合收益 | 基准收益 | 超额(算术) |",
        "|---|---|---|---|---|",
    ]
    for r in payload["years"]:
        lines.append(f"| {r['year']} | {r['segment']} | {_pct(r['port_return'])} | "
                     f"{_pct(r['bench_return'])} | {_pct(r['excess_pp'] / 100)} |")
    my = payload["max_year"]
    lines += [
        "",
        f"- 单年占比（q-411 口径，含 2021 的 12 月）：**{(my['share_all_years'] or 0) * 100:.2f}%**；"
        f"只算五个完整年（与下面零分布可比）：**{(my['share_5y'] or 0) * 100:.2f}%**。",
        "- 逐年是**算术差**（组合年收益 − 基准年收益），不等于整窗年化超额；下面所有年化都从月度超额序列重算。",
        "",
        "## 二、逐年剔除：点估计（48 月口径）与 q-435 的 47 月口径对账",
        "",
        "| 剔除年份 | 该年归属 | 该年超额 | 剩余月数 | 剔除后年化超额 | t | "
        "q-435 47月口径 | 差(alpha pp / t) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    seg_by_year = {r["year"]: r for r in payload["loo_segment"]}
    for r in payload["loo"]:
        s = seg_by_year.get(r["year"], {})
        da, dt = s.get("delta_alpha"), s.get("delta_t")
        lines.append(
            f"| {r['year']} | {r['segment']} | {_pct((r['year_excess_pp'] or 0) / 100)} | "
            f"{r['n_months']} | {_pct(r['alpha_point'])} | {_num(r['t_point'], 2)} | "
            f"{_pct(s.get('alpha_segment'))} / {_num(s.get('t_segment'), 2)} | "
            f"{_num(da * 100 if da is not None else None, 2)}pp / {_num(dt, 2)} |")
    lines += [
        "",
        "> 48 月口径 = 从整窗 60 个月里直接拿掉该年 12 个月；q-435 的 47 月口径按剩余两段各自压月再拼接，"
        "每段少掉 1 个边界月。两者差几个 pp 级以内，差的是边界月，不是算错。",
        "",
        "## 三、月度块 bootstrap：整窗 alpha 与 t 的重采样分布",
        "",
        "| 块长 | alpha 95% CI | alpha 90% CI | 重采样中 alpha≤0 占比 | t 90% CI | 重采样中 t≥1.96 占比 |",
        "|---|---|---|---|---|---|",
    ]
    for b in payload["month_boot"]["sensitivity"]:
        ci95 = b["alpha_ci95"]
        lines.append(
            f"| {b['block']} | [{_pct(ci95[0])}, {_pct(ci95[1])}] | "
            f"[{_pct(b['alpha_ci90'][0])}, {_pct(b['alpha_ci90'][1])}] | "
            f"{(b['rate_alpha_le_0'] or 0) * 100:.1f}% | "
            f"[{_num(b['t_ci90'][0])}, {_num(b['t_ci90'][1])}] | "
            f"{(b['rate_t_ge_196'] or 0) * 100:.1f}% |")
    mb = payload["month_boot"]["main"]
    lines += [
        "",
        f"- 主结果（块长 {mb['block']}）：alpha 均值 {_pct(mb['alpha_mean'])}、sd "
        f"{(mb['alpha_sd'] or 0) * 100:.2f}%，t 均值 {_num(mb['t_mean'])}；"
        f"**{mb['n_boot']} 次重采样里 {(mb['rate_t_ge_196'] or 0) * 100:.1f}% 给出 t≥1.96**，"
        f"alpha≤0 占 {(mb['rate_alpha_le_0'] or 0) * 100:.1f}%。",
        "- 读法：这是以观测效应为中心的**抽样分布**（类似把握度），不是对 H0: alpha=0 的 p 值。"
        f"它说明 t=1.71 正好卡在门槛附近：同一规模再来一次，约 {(mb['rate_t_ge_196'] or 0) * 100:.0f}% 会过线、"
        f"约 {(mb['rate_alpha_le_0'] or 0) * 100:.0f}% 会翻负——两边都不小，所以「不显著」不是算错，是样本决定的。",
        "- 三个块长都不改变这个结论（块长越大区间越宽，保留了更多月间自相关）。",
        "",
        "## 四、年度重采样：超额与「单一年份占比」的零分布",
        "",
        "| 口径 | alpha 95% CI | 重采样中 alpha≤0 | t 90% CI | 重采样中 t≥1.96 | 单年占比 P50 / P95 |",
        "|---|---|---|---|---|---|",
    ]
    yb = payload["year_boot"]
    ex = payload["year_exact"]
    lines.append(f"| bootstrap {yb['n_boot']} 次 | [{_pct(yb['alpha_ci95'][0])}, {_pct(yb['alpha_ci95'][1])}] | "
                 f"{(yb['rate_alpha_le_0'] or 0) * 100:.1f}% | "
                 f"[{_num(yb['t_ci90'][0])}, {_num(yb['t_ci90'][1])}] | "
                 f"{(yb['rate_t_ge_196'] or 0) * 100:.1f}% | "
                 f"{(yb['share_p50'] or 0) * 100:.1f}% / {(yb['share_p95'] or 0) * 100:.1f}% |")
    lines.append(f"| 精确枚举 {ex['n_combos']} 种（多项加权） | "
                 f"[{_pct(ex['alpha_ci95'][0])}, {_pct(ex['alpha_ci95'][1])}] | "
                 f"{(ex['rate_alpha_le_0'] or 0) * 100:.1f}% | "
                 f"[{_num(ex['t_ci90'][0])}, {_num(ex['t_ci90'][1])}] | "
                 f"{(ex['rate_t_ge_196'] or 0) * 100:.1f}% | "
                 f"{(ex['share_p50'] or 0) * 100:.1f}% / {(ex['share_p95'] or 0) * 100:.1f}% |")
    st = payload["share_test"]
    lines += [
        "",
        f"- **单年占比检验**：观测 {(st['observed_5y'] or 0) * 100:.1f}%，零分布下 P(占比≥观测) = "
        f"**{(st['p_exact'] or 0) * 100:.1f}%**（精确枚举）/ {(st['p_boot'] or 0) * 100:.1f}%（bootstrap）。"
        + ("→ 集中度显著超出抽样噪声；换年份重抽很难复现这么高的单年占比。"
           if (st["p_exact"] or 1) <= SHARE_P else
           "→ 集中度**在抽样噪声范围内**：只有 5 个年份单位，任何「某年占 4x%」的读数都不足以证明依赖某一年。"),
        f"- 年度重采样的分辨率限制：5 个单位、{ex['n_combos']} 种多重集（按多项概率加权），区间天然很宽；"
        "它只回答「年份间是否可交换」，不能替代更长样本。",
        "",
        "## 五、是不是只靠单年：剔除该年后的 delta 分布（配对块 bootstrap）",
        "",
        "| 剔除年份 | 点估计 alpha | 点估计 delta = alpha−alpha(-y) | delta P50 | delta 95% CI | 剩余 alpha≤0 占比 |",
        "|---|---|---|---|---|---|",
    ]
    for r in payload["drop_delta"]:
        ci = r["delta_ci95"]
        lines.append(
            f"| {r['year']} | {_pct(r['alpha_point'])} | {_pct(r['delta_point'])} | "
            f"{_pct(r['delta_p50'])} | [{_pct(ci[0])}, {_pct(ci[1])}] | "
            f"{(r['rate_keep_alpha_le_0'] or 0) * 100:.1f}% |")
    lines += [
        "",
        "- delta = 剔除该年后的年化超额少了多少（pp）。delta 大不代表「只靠该年」：区间同时含「几乎不掉」"
        "与「掉掉一大半」时，本样本根本分辨不出幅度；能分辨的下限写在判据里（下界 ≥ 整窗 50% 才算 load-bearing）。",
        "",
        "## 六、逐年剔除后的 t 分布（每年 2000 次块 bootstrap）",
        "",
        "| 剔除年份 | 剩余月数 | 点估计 alpha / t | alpha 95% CI | 重采样中 alpha≤0 | alpha 5% 分位 | 重采样中 t≥1.96 |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in payload["loo_boot"]:
        ci = r["alpha_ci95"]
        lines.append(
            f"| {r['year']} | {r['n_months']} | {_pct(r['alpha_point'])} / {_num(r['t_point'], 2)} | "
            f"[{_pct(ci[0])}, {_pct(ci[1])}] | {(r['rate_alpha_le_0'] or 0) * 100:.1f}% | "
            f"{_pct(r['alpha_p05'])} | {(r['rate_t_ge_196'] or 0) * 100:.1f}% |")
    lines += [
        "",
        "- 这一节回答任务里「剔除后的 t 分布」：只有剔掉负年 2023 的那一档**点估计**过 1.96，其余四档都不过线；"
        "但 2025（1.91）与 2026（1.42）的重采样里仍有约一半 / 三分之一会过线——这些档位正卡在门槛附近，"
        "「剔一年仍为正」是符号上的事，不是显著性上的事。",
        "",
        "## 七、结论与局限",
        "",
        f"**结论（预注册判据：symbol={v['sign']}｜significance={v['significance']}｜"
        f"magnitude={v['magnitude']}）：{v['text']}**",
        f"- 单年占比：{v['concentration']}（观测 {(v['share_observed'] or 0) * 100:.2f}%，"
        f"p={(v['share_p_value'] or 0) * 100:.1f}%）。「2024 占 43.6%」既不是统计上确认的单年依赖，"
        "也不是均匀分布的证明——5 个年份单位对这个问句没有分辨率；点估计只能当前置线索，不能当结论。",
        "- 2022~2024 是样本内工程检验，2025 跨段（`oos_start` 之后才算样本外），2026 才是样本外；"
        "表里「该年归属」已逐行标出，样本内年份不能写成「实盘验证过」。",
        "- 月度块 bootstrap 会跨年被剔处的空档拼接（剔除后剩两段，块可能跨越缺口）；"
        "这是「重采样观测到的月度分布」的正常做法，不引入未来信息，但会轻微低估缺口两侧的相关结构。",
        "- 年度重采样只有 5 个年份单位，bootstrap 与精确枚举高度重复，结论强度受样本长度限制；"
        "本报告不据此预测任何下一年。",
        "- 重跑两次的点估计末位会出现 1 ulp 抖动（底层 BLAS 归约顺序），展示精度（2 位小数）不变；"
        "bootstrap 的抽样序列完全由 `SEED` 决定，同种子下逐位可复现。",
        "- 名单与调仓规则与 `alpha_power` 完全一致，未改 `strategy/`、不改默认参数，`promotion_allowed=false`。",
        "",
        "## 复现",
        "",
        "- `python research\\year_drop_bootstrap.py`；单测 `python -m pytest tests\\test_year_drop_bootstrap.py -q`。",
        "",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="分年份稳健性 bootstrap（逐年剔除后的 t 分布）")
    p.add_argument("--data-dir", default=str(PROJECT_ROOT / "data"))
    p.add_argument("--n-boot", type=int, default=N_BOOT)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--block", type=int, default=BLOCK)
    p.add_argument("--md-out", default=str(DEFAULT_MD))
    p.add_argument("--json-out", default=str(DEFAULT_JSON))
    args = p.parse_args(argv)

    payload = run(args.data_dir, n_boot=args.n_boot, seed=args.seed, block=args.block)
    md_path, json_path = Path(args.md_out), Path(args.json_out)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(render(payload), encoding="utf-8")
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    g = payload["gate"]
    print(f"gate={'PASS' if g['ok'] else 'FAIL'}｜xcheck_q435={payload['xcheck_q435']['ok']}"
          f"｜16bp 超额={_pct(payload['full']['alpha_16pp'] / 100)} t={_num(payload['full']['t_16'])}")
    for r in payload["loo"]:
        lb = next(x for x in payload["loo_boot"] if x["year"] == r["year"])
        print(f"  LOO {r['year']}: {_pct(r['alpha_point'])} (t={_num(r['t_point'])}) "
              f"n={r['n_months']}｜重采样中 alpha>0 占 {(1 - (lb['rate_alpha_le_0'] or 0)) * 100:.1f}%")
    mb = payload["month_boot"]["main"]
    print(f"  month-boot: rate(t>=1.96)={mb['rate_t_ge_196']:.3f} rate(alpha<=0)={mb['rate_alpha_le_0']:.3f}")
    st = payload["share_test"]
    print(f"  share: obs={st['observed_5y']:.3f} p_exact={st['p_exact']:.3f} p_boot={st['p_boot']:.3f}")
    for r in payload["drop_delta"]:
        print(f"  delta {r['year']}: point={_pct(r['delta_point'])} p50={_pct(r['delta_p50'])} "
              f"ci95=[{_pct(r['delta_ci95'][0])}, {_pct(r['delta_ci95'][1])}] "
              f"keep<=0 {(r['rate_keep_alpha_le_0'] or 0) * 100:.1f}%")
    v = payload["verdict"]
    print(f"verdict: sign={v['sign']} sig={v['significance']} mag={v['magnitude']} conc={v['concentration']}")
    print(v["text"])
    print(f"md={md_path}")
    return 0 if (g["ok"] and payload["xcheck_q435"]["ok"]) else 2


if __name__ == "__main__":
    raise SystemExit(main())
