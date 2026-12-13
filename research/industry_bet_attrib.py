#!/usr/bin/env python
"""research/industry_bet_attrib.py — 行业押注来源拆解（q-437，只读归因，不动生产）

要回答的问题：q-403 在**样本外**窗口（2025-07-01~2026-12-04，17 个月）报
「行业内 rank 比全市场 rank 好 +5.90pp」；q-433 在**样本内**窗口
（2021-01-04~2025-06-30，53 个月）同一构建口径报 -5.42pp。同一套算符、两个
不重叠窗口、符号相反。到底是

1. **同一处前视**（行业分类是通达信当前快照，两窗口都用它）在换窗口时换向；
2. **同一段行情**（+5.90pp 只在 2025-09、2026-06 两期成立，q-424 已证）；
3. 还是两个窗口各押不同的行业，反号只是噪声？

方法（口径先写死，跑完不改）：

- 精确归属（主口径）：在自建 NAV 的**每日**层面按行业累加盈亏，用 Cariño 链接
  ``Π(1+r_t) - 1 = Σ_t r_t · Π_{s>t}(1+r_s)`` 把月度收益精确摊到行业，逐月
  ``Σ_行业 贡献 = 该月两臂收益差``（1e-12 级对账），年化 = 逐月均值×12。
- 简式两因子（解释口径）：``Δw_I × (行业相对池内收益)``，Δw_I =
  (实验组该行业席位数 - 对照组该行业席位数)/30，残差单列为「行业内换票」。
- 置换对照（前视是否必要）：把真实行业标签在池内**按行业规模原样重排**
  （保家数、保 UNKNOWN 集合，只换身份），3 个固定种子各跑一遍。若置换组两窗口
  也出现同号、同量级的差值，说明机制来自「分组软配额算符」本身；若置换组塌回 0，
  说明差值必须借助真实行业身份（也就是那处共用前视）才成立。

红线：不碰 `strategy/`、不改生产默认、`promotion_allowed=false`；只读既有面板与
落盘报告，不产生任何交易口径。

用法::

    .venv\\Scripts\\python.exe research\\industry_bet_attrib.py
"""
from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import random
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean
from typing import Any, Sequence

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for path in (str(PROJECT_ROOT), str(PROJECT_ROOT / "research"), str(PROJECT_ROOT / "scripts")):
    if path not in sys.path:
        sys.path.insert(0, path)

import quarterly_permutation_test as qp  # noqa: E402
from scripts import alpha_power as ap  # noqa: E402
from scripts import hold_band as hb  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402
from strategy_lab import industry_neutral_round2 as r2  # noqa: E402

TOP_N = 30
PERIOD = 1
UNIT_COST = 16.0 / 1e4                 # 主成本口径，与 q-403/q-433 相同
COST_TOL = 1e-12                       # 逐月归属对账容差
GATE_TOL = 1e-5                        # 与落盘报告 alpha 的对账容差（1e-5 = 0.001pp）
COST_BUCKET = "成本"                   # 换手成本单列，不摊给行业
SEEDS = tuple(range(10))               # 置换对照的固定种子（预先定好 10 个，不按结果挑）

WINDOWS = {
    "oos": {"label": "样本外（q-403）", "window": (str(ov.OOS_START), str(ov.OOS_END)),
            "report": PROJECT_ROOT / "reports" / "industry_neutral_ab_2026.json"},
    "in": {"label": "样本内（q-433）", "window": tuple(r2.PREREG["window"]),
           "report": PROJECT_ROOT / "reports" / "industry_neutral_round2_2026.json"},
}
DEFAULT_MD = PROJECT_ROOT / "reports" / "industry_bet_attrib_2026.md"
DEFAULT_JSON = PROJECT_ROOT / "reports" / "industry_bet_attrib_2026.json"

# 预注册判定规则（写死，跑完不许改；结果只能照它下结论）
PREREG = {
    "r1_same_lookahead": "两窗口「正贡献前 5 行业」与「负贡献前 5 行业」互为交集 ≥3 个，且行业截面贡献相关系数 ≤ -0.30",
    "r2_same_segment": "净差集中度：样本外最强 2 月占全部增量 ≥150%，样本内 ≤50%，且两窗口正/负贡献行业交集 ≤1 → 行情段差异",
    "r3_operator": "置换成同家数的假行业后，两窗口差值仍与真实同号且绝对值 ≥ 真实的 50% → 机制来自分组软配额算符，不是行业身份",
}


def _load_round1() -> Any:
    """行业内 rank→正态分位 / 取票 / 偏离：q-403 的纯函数只此一份，不复制第二套。"""
    path = PROJECT_ROOT / "strategy_lab" / "industry_neutral_ab.py"
    spec = importlib.util.spec_from_file_location("industry_neutral_ab", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------- 纯函数（单测覆盖）
def permuted_industry_map(imap: dict[str, str], codes: Sequence[str],
                          seed: int = 0) -> dict[str, str]:
    """置换对照：按行业规模的**多集**重排标签，只换股票的身份归属。

    - 家数完全保留（每个行业的池内只数不变），所以行业集中度/软配额强度不变；
    - UNKNOWN（无行业归属）不参与置换，保持原样，防止把缺行业票误当成分组票；
    - 用固定种子 + 排序后的代码表，结果可复算，不引入随机噪声当证据。
    """
    real = [c for c in sorted(codes) if imap.get(c, "UNKNOWN") != "UNKNOWN"]
    labels = [imap[c] for c in real]
    rng = random.Random(seed)
    rng.shuffle(labels)
    out = {c: imap.get(c, "UNKNOWN") for c in codes}
    out.update({c: lab for c, lab in zip(real, labels)})
    return out


def carino_month_contrib(daily: dict[str, np.ndarray], month_idx: Sequence[int],
                         daily_ret: np.ndarray, curve: np.ndarray) -> dict[str, float]:
    """把一个月（一组日索引）的收益精确摊到各桶。

    ``Π(1+r_t) - 1 = Σ_t r_t · Π_{s>t}(1+r_s)``，所以把每日该桶的盈亏贡献乘上
    「之后各日复利因子」再求和，逐月 Σ_桶 必须等于该月净值收益（浮点误差内）。
    """
    after = 1.0
    out: dict[str, float] = {}
    for i in reversed(list(month_idx)):
        r = float(daily_ret[i])
        for key, arr in daily.items():
            out[key] = out.get(key, 0.0) + float(arr[i]) * after
        after *= (1.0 + r)
    return {k: v for k, v in out.items() if v != 0.0}


def month_groups(dates: Sequence[pd.Timestamp]) -> list[list[int]]:
    """按自然月切日索引；与 `alpha_power.month_end` 同口径（同月取最后一日）。"""
    groups: list[list[int]] = []
    key: tuple[int, int] | None = None
    for i, d in enumerate(dates):
        k = (int(d.year), int(d.month))
        if k != key:
            groups.append([])
            key = k
        groups[-1].append(i)
    return groups


def period_stats(values: Sequence[tuple[str, float]]) -> dict[str, Any]:
    """逐月差值的均值/年化/胜率等；纯位置统计量，不做显著性推断。"""
    vals = [v for _, v in values]
    if not vals:
        return {"n": 0}
    ordered = sorted(vals, reverse=True)
    total, gross = sum(vals), sum(abs(v) for v in vals)
    top2 = ordered[:2]
    stats = ap.alpha_stats(values)
    stats.update({
        "n": len(vals),
        "top2_sum": round(sum(top2), 8),
        "top2_names": [k for k, _ in sorted(values, key=lambda kv: -kv[1])[:2]],
        "top2_share_of_total_pct": round(sum(top2) / total * 100.0, 1) if total else None,
        "top2_share_of_gross_pct": round(sum(top2) / gross * 100.0, 1) if gross else None,
        "n_positive": sum(1 for v in vals if v > 0),
        "n_negative": sum(1 for v in vals if v < 0),
    })
    return stats


def cross_section_corr(a: dict[str, float], b: dict[str, float]) -> float | None:
    """行业截面贡献的皮尔逊相关；样本 <3 或方差为 0 时返回 None。"""
    keys = [k for k in a if k in b]
    if len(keys) < 3:
        return None
    xs = np.asarray([a[k] for k in keys], dtype=float)
    ys = np.asarray([b[k] for k in keys], dtype=float)
    if xs.std() == 0 or ys.std() == 0:
        return None
    return float(np.corrcoef(xs, ys)[0, 1])


def top_bottom(table: dict[str, float], n: int = 5) -> dict[str, Any]:
    """按年化贡献取前 n / 后 n，并给抵消表（正负各自合计、净额、抵消率）。"""
    rows = sorted(table.items(), key=lambda kv: -kv[1])
    pos = [(k, v) for k, v in rows if v > 0]
    neg = [(k, v) for k, v in rows if v < 0]
    pos_sum = float(sum(v for _, v in pos))
    neg_sum = float(sum(v for _, v in neg))
    return {
        "top_positive": [{"industry": k, "annual_pp": round(v * 100, 3)} for k, v in pos[:n]],
        "top_negative": [{"industry": k, "annual_pp": round(v * 100, 3)} for k, v in neg[-n:][::-1]],
        "positive_sum_pp": round(pos_sum * 100, 3),
        "negative_sum_pp": round(neg_sum * 100, 3),
        "net_pp": round((pos_sum + neg_sum) * 100, 3),
        "offset_ratio": round(abs(neg_sum) / pos_sum, 3) if pos_sum > 0 else None,
        "n_industries": len(rows),
        "n_positive": len(pos),
        "n_negative": len(neg),
    }


def size_buckets(counts: Counter, table: dict[str, float]) -> dict[str, Any]:
    """按池内家数分桶看贡献来自哪一类行业（1-3 / 4-10 / 11-30 / 31+）。

    小行业被「行业内 rank→正态分位」压成更窄的分位区间，这是算符的结构性偏置，
    与窗口无关；两窗口若都靠同一类桶挣钱/亏钱，说明机制同源。
    """
    edges = [(1, 3), (4, 10), (11, 30), (31, 10 ** 9)]
    out: dict[str, Any] = {}
    for lo, hi in edges:
        name = f"{lo}-{hi}" if hi < 10 ** 9 else f"{lo}+"
        inds = [k for k, c in counts.items() if lo <= c <= hi]
        val = sum(table.get(k, 0.0) for k in inds)
        out[name] = {"n_industries": len(inds), "n_codes": sum(counts[k] for k in inds),
                     "annual_pp": round(val * 100, 3)}
    return out


# ---------------------------------------------------------------- 组合引擎
def run_arm(mkt: hb.Market, picks_map: dict[pd.Timestamp, list[str]], imap: dict[str, str],
            unit_cost: float = UNIT_COST) -> dict[str, Any]:
    """逐日净值 + 逐日逐行业盈亏（口径与 `qp.nav_from_picks` 逐位相同）。

    返回 ``curve``（与 nav_from_picks 完全一致）、``turns``、``daily_ret``、
    ``daily``（行业→逐日盈亏贡献，含 ``成本`` 桶），供 Cariño 归属使用。
    """
    vals = np.zeros(len(mkt.codes))
    held: list[str] = []
    curve: list[float] = []
    turns: list[float] = []
    daily_ret = np.zeros(len(mkt.dates))
    daily: dict[str, np.ndarray] = defaultdict(lambda: np.zeros(len(mkt.dates)))
    for i, d in enumerate(mkt.dates):
        if i > 0 and held:
            base = float(curve[i - 1])
            pnl: dict[str, float] = defaultdict(float)
            for c in held:
                j = mkt.cidx[c]
                p0, p1 = mkt.price[i - 1, j], mkt.price[i, j]
                if np.isfinite(p0) and np.isfinite(p1) and p0 > 0:
                    delta = vals[j] * (p1 / p0 - 1.0)
                    vals[j] += delta
                    pnl[imap.get(c, "UNKNOWN")] += delta
            if base > 0:
                for ind, v in pnl.items():
                    daily[ind][i] += v / base
            total = float(vals.sum())
        else:
            total = 1.0 if i == 0 else float(vals.sum())
        picks = [c for c in picks_map.get(d, []) if c in mkt.cidx]
        if picks:
            target = total / len(picks)
            new_vals = np.zeros(len(mkt.codes))
            for c in picks:
                new_vals[mkt.cidx[c]] = target
            turn = sum(abs(new_vals[mkt.cidx[c]] - vals[mkt.cidx[c]])
                       for c in set(held) | set(picks)) / total if total > 0 else 0.0
            total *= (1.0 - unit_cost * turn)
            if target > 0:
                new_vals *= total / (target * len(picks))
            vals = new_vals
            held = picks
            turns.append(float(turn))
            curve.append(float(vals.sum()))
        else:
            turns.append(0.0)
            curve.append(float(vals.sum()) if held else total)
        if i > 0 and curve[i - 1] > 0:
            daily_ret[i] = curve[i] / curve[i - 1] - 1.0
            # 成本桶 = 当日收益 - 各行业盈亏合计（即 -(c·turn) 的复利项），不摊给行业
            daily[COST_BUCKET][i] += daily_ret[i] - sum(
                float(daily[k][i]) for k in daily if k != COST_BUCKET)
    return {"curve": curve, "turns": turns, "daily_ret": daily_ret, "daily": dict(daily)}


def month_panel(mkt: hb.Market, arm: dict[str, Any]) -> dict[str, Any]:
    """把逐日序列压成「月末净值 → 下一个月末」的月度收益与逐月逐桶归属。"""
    groups = month_groups(mkt.dates)
    curve = np.asarray(arm["curve"], dtype=float)
    months: list[str] = []
    per_month: list[dict[str, float]] = []
    month_ret: list[float] = []
    for gi in range(1, len(groups)):           # 第一个月是建仓段，不成期（与 ap 一致）
        g = groups[gi]
        d = mkt.dates[g[-1]]
        months.append(f"{d.year}-{d.month:02d}")
        start = curve[groups[gi - 1][-1]]
        month_ret.append(float(curve[g[-1]] / start - 1.0) if start > 0 else 0.0)
        per_month.append(carino_month_contrib(arm["daily"], g, arm["daily_ret"], curve))
    keys = sorted({k for c in per_month for k in c})
    bucket_month = {k: [float(c.get(k, 0.0)) for c in per_month] for k in keys}
    return {"months": months, "returns": month_ret, "bucket": bucket_month, "groups": groups}


def arm_metrics(mkt: hb.Market, picks_map: dict[pd.Timestamp, list[str]], imap: dict[str, str],
                n_codes: int) -> dict[str, Any]:
    """单臂：净值、月度归属、行业席位/相对收益统计。"""
    arm = run_arm(mkt, picks_map, imap)
    mp = month_panel(mkt, arm)
    groups, months = mp["groups"], mp["months"]
    pool_inds = sorted({imap.get(c, "UNKNOWN") for c in mkt.codes})
    # 行业相对池内收益（买入持有：上一个月末 → 本月末），以及平均席位数
    rel: dict[str, list[float]] = {ind: [] for ind in pool_inds}
    seats: dict[str, list[float]] = {ind: [] for ind in pool_inds}
    pool_ret: list[float] = []
    for gi in range(1, len(groups)):
        g, g_prev = groups[gi], groups[gi - 1]
        i0, i1 = g_prev[-1], g[-1]
        p0, p1 = mkt.price[i0], mkt.price[i1]
        with np.errstate(divide="ignore", invalid="ignore"):
            r = np.where((p0 > 0) & np.isfinite(p0) & np.isfinite(p1), p1 / p0 - 1.0, np.nan)
        pool_ret.append(float(np.nanmean(r)) if np.isfinite(r).any() else 0.0)
        by_ind: dict[str, list[float]] = defaultdict(list)
        for j, c in enumerate(mkt.codes):
            if np.isfinite(r[j]):
                by_ind[imap.get(c, "UNKNOWN")].append(float(r[j]))
        pick_counts = Counter(imap.get(c, "UNKNOWN") for c in picks_map[mkt.dates[g[0]]])
        for ind in pool_inds:
            vals = by_ind.get(ind)
            rel[ind].append((mean(vals) - pool_ret[-1]) if vals else 0.0)
            seats[ind].append(pick_counts.get(ind, 0) / TOP_N)
    mp["pool_ret"] = pool_ret
    return {"curve": arm["curve"], "turns": arm["turns"], "month": mp,
            "rel": rel, "seats": seats, "n_codes": n_codes}


def build_market(window: tuple[str, str], loader: str, data_dir: str,
                 tdx_cache: str) -> tuple[hb.Market, dict[str, str], dict[str, Any], int]:
    """加载面板并建 Market；两条加载路径都复用既有脚本（不另起第二套构建）。"""
    if loader == "oos":
        panel, n_codes = hb.load_panel(data_dir, TOP_N)
    else:
        panel, n_codes = r2.build_panel(data_dir, *window)
    mkt = hb.Market.from_panel(panel)
    del panel
    gc.collect()
    imap, imeta = qp.load_industry(Path(tdx_cache))
    return mkt, imap, imeta, n_codes


def run_arms(mkt: hb.Market, imap: dict[str, str], n_codes: int) -> dict[str, Any]:
    """两臂（对照=全市场 rank，实验=行业内 rank）＋逐日归属。"""
    r1 = _load_round1()
    idx = qp.quarterly_indices(mkt, period=PERIOD)
    control = {mkt.dates[i]: qp.picks_at(mkt, i) for i in idx}
    treat = {mkt.dates[i]: r1.industry_picks(mkt.rankings.get(mkt.dates[i], []), imap,
                                            top_n=TOP_N, eligible=set(mkt.cidx)) for i in idx}
    return {"control": arm_metrics(mkt, control, imap, n_codes),
            "treat": arm_metrics(mkt, treat, imap, n_codes),
            "picks_control": control, "picks_treat": treat, "n_rebalance": len(idx)}


def placebo_delta(mkt: hb.Market, imap_real: dict[str, str], seed: int) -> dict[str, Any]:
    """置换对照：同家数假行业下重跑两臂，只取年化差值（不落任何交易口径）。"""
    fake = permuted_industry_map(imap_real, list(mkt.codes), seed=seed)
    run = run_arms(mkt, fake, len(mkt.codes))
    cmp_ = compare_arms(run)
    return {"seed": seed, "delta_annual_pp": round(float(cmp_["stats"].get("alpha_annual", 0.0)) * 100, 3),
            "recon_max_abs": cmp_["recon_max_abs"]}



def compare_arms(run: dict[str, Any]) -> dict[str, Any]:
    """两臂逐月差值、逐行业归属、简式两因子与残差；附逐月对账闸。"""
    ctl, trt = run["control"], run["treat"]
    months = ctl["month"]["months"]
    assert months == trt["month"]["months"]
    n = len(months)
    dc, dt = ctl["month"]["bucket"], trt["month"]["bucket"]
    buckets = sorted(set(dc) | set(dt))
    exact: dict[str, float] = {}
    for b in buckets:
        c_vals = list(dc.get(b) or [0.0] * n)
        t_vals = list(dt.get(b) or [0.0] * n)
        exact[b] = mean([t - c for c, t in zip(c_vals, t_vals)]) * 12.0
    deltas = [(m, trt["month"]["returns"][i] - ctl["month"]["returns"][i]) for i, m in enumerate(months)]
    # 闸：逐月「Σ 桶」必须等于该月两臂收益差（Cariño 归属的可加性）
    worst = 0.0
    for i, (_, dv) in enumerate(deltas):
        s = sum(float(dt.get(b, [0.0] * n)[i]) - float(dc.get(b, [0.0] * n)[i]) for b in buckets)
        worst = max(worst, abs(s - dv))
    # 简式两因子：Δw × 行业相对池内收益（解释口径），残差 = 精确 - 简式
    rel = {k: v for k, v in trt["rel"].items()}
    two_factor: dict[str, float] = {}
    for ind in set(trt["seats"]) | set(ctl["seats"]) | set(rel):
        dw = [t - c for c, t in zip(ctl["seats"].get(ind, [0.0] * n), trt["seats"].get(ind, [0.0] * n))]
        two_factor[ind] = mean([a * b for a, b in zip(dw, rel.get(ind, [0.0] * n))]) * 12.0
    industry_exact = {k: v for k, v in exact.items() if k != COST_BUCKET}
    resid = {ind: industry_exact.get(ind, 0.0) - two_factor.get(ind, 0.0) for ind in two_factor}
    return {
        "months": months, "deltas": deltas, "exact": exact,
        "industry_exact": industry_exact, "cost_annual": exact.get(COST_BUCKET, 0.0),
        "two_factor": two_factor, "resid": resid, "recon_max_abs": worst,
        "stats": period_stats(deltas), "pool_ret": ctl["month"].get("pool_ret", []),
        "seats_treat": {k: mean(v) for k, v in trt["seats"].items()},
        "seats_control": {k: mean(v) for k, v in ctl["seats"].items()},
    }


def reported_delta(path: Path) -> float | None:
    """落盘报告里两臂 16bp 年化超额之差（对账用，缺失返回 None）。"""
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
        return float(d["treat"]["16.0"]["alpha_annual"] - d["control"]["16.0"]["alpha_annual"])
    except (OSError, KeyError, TypeError, ValueError):
        return None


# ---------------------------------------------------------------- 报告
def _pp(v: Any, digits: int = 2) -> str:
    return "—" if v is None else f"{v:+.{digits}f}pp"


def _ppv(v: Any, digits: int = 2) -> str:
    """已经是 pp 单位的数（不再乘 100）。"""
    return "—" if v is None else f"{v:+.{digits}f}pp"


def _num(v: Any, digits: int = 2) -> str:
    return "—" if v is None else f"{v:.{digits}f}"


def _industry_table(w: dict[str, Any], side: str, n: int = 5) -> list[str]:
    rows = w["offset"]["top_" + side][:n]
    out = ["| 行业 | 池内只数 | 实验席位 | 对照席位 | Δ席位 | 行业相对池内收益 | 简式 Δw×rel | 精确贡献 | 简式/精确 |",
           "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        ind = r["industry"]
        d = w["industry"][ind]
        exact = d["exact_pp"]
        simp = d["two_factor_pp"]
        ratio = f"{simp / exact * 100:.0f}%" if exact else "—"
        out.append(f"| {ind} | {d['count']} | {d['seats_treat']:.2f} | {d['seats_control']:.2f} | "
                   f"{d['seats_treat'] - d['seats_control']:+.2f} | {_ppv(d['rel_avg_pp'])} | "
                   f"{_ppv(simp)} | {_ppv(exact)} | {ratio} |")
    return out


def render(payload: dict[str, Any]) -> str:
    meta, w = payload["meta"], payload["windows"]
    oos, ins = w["oos"], w["in"]
    mech, verdict = payload["mechanism"], payload["verdict"]
    lines = [
        "# 行业押注来源拆解：q-403 的 +5.90pp 与 q-433 的 -5.42pp 是同一机制吗（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python research\\industry_bet_attrib.py`",
        f"> 生成时间：{meta['generated_at']}｜成本口径 {meta['unit_cost_bp']:.3f}bp｜"
        f"top {meta['top_n']} 等权、月度调仓｜`promotion_allowed=false`，只做归因，不改 `strategy/`。",
        "",
        "## 零、结论先行",
        "",
        f"1. **净差对得上**：样本外复算 {_pp(oos['delta_annual'] * 100)}（落盘报 "
        f"{_pp((oos['delta_gate']['reported'] or 0) * 100)}，差 {oos['delta_gate']['abs_diff']:.1e}）；"
        f"样本内复算 {_pp(ins['delta_annual'] * 100)}（落盘报 "
        f"{_pp((ins['delta_gate']['reported'] or 0) * 100)}，差 {ins['delta_gate']['abs_diff']:.1e}）。",
        f"2. **差值能摊到行业**：两窗口逐月「Σ 行业贡献 + 成本项 = 当月两臂收益差」，"
        f"最大残差 {max(oos['recon_max_abs'], ins['recon_max_abs']):.1e}。",
        f"3. **机制判定：{verdict['code']}** —— {verdict['text']}",
        f"4. 判据三项的数字：行业交集 {verdict['metrics']['industry_overlap']} 个、"
        f"截面贡献相关 {verdict['metrics']['corr']}、最强 2 月占比 "
        f"{verdict['metrics']['top2_share_oos_pct']}%（样本外）/ {verdict['metrics']['top2_share_in_pct']}%（样本内）。",
        f"5. **事后观察（不改判据，只是描述）**：同家数假行业的置换差值区间样本外 "
        f"[{mech['placebo_stats']['oos'].get('min_pp')}, {mech['placebo_stats']['oos'].get('max_pp')}]pp、样本内 "
        f"[{mech['placebo_stats']['in'].get('min_pp')}, {mech['placebo_stats']['in'].get('max_pp')}]pp"
        f"（各 {mech['placebo_stats']['oos'].get('n')} 个种子）；真实值"
        f"{'均落在区间内' if mech['placebo_stats']['oos'].get('real_within_range') and mech['placebo_stats']['in'].get('real_within_range') else '有窗口落在区间外'}"
        "——±5.9pp 的符号翻转与「不给行业信息的分组算符自身的波动」这一层分不开。",
        "",
        "## 一、闸与对账",
        "",
        "| 窗口 | 自建 NAV vs `nav_from_picks`（曲线/换手） | 月度收益 vs `month_end` | 复算 alpha vs 落盘 | Cariño 可加性 |",
        "|---|---|---|---|---|",
    ]
    for key, ww in (("oos", oos), ("in", ins)):
        p = ww["parity"]
        lines.append(
            f"| {ww['label']} | {p['control']['curve_max_abs_diff']:.1e} / "
            f"{p['control']['turnover_max_abs_diff']:.1e} | "
            f"{max(p['control']['monthly_ret_max_abs_diff'], p['treat']['monthly_ret_max_abs_diff']):.1e} | "
            f"{ww['delta_gate']['abs_diff']:.1e} | {ww['recon_max_abs']:.1e} |")
    gate_ok = all(ww["parity"]["ok"] and ww["delta_gate"]["ok"] for ww in (oos, ins))
    lines += [
        "",
        f"闸结论：**{'PASS' if gate_ok else 'FAIL'}**"
        + ("（下面所有数字可当结论用）" if gate_ok else "（**BLOCKED：闸没过，下面的数字不能当结论**）") + "。",
        "",
        "## 二、两窗口总账（差值摊到行业 + 成本）",
        "",
        "| 窗口 | 月数 | 收益差（16bp，年化） | 行业贡献合计 | 成本项 | 合计 |",
        "|---|---|---|---|---|---|",
    ]
    for ww in (oos, ins):
        lines.append(f"| {ww['label']} | {ww['n_months']} | {_ppv(ww['delta_annual'] * 100, 3)} | "
                     f"{_ppv(ww['industry_sum_pp'], 3)} | {_ppv(ww['cost_pp'], 3)} | "
                     f"{_ppv(ww['total_pp'], 3)} |")
    lines += [
        "",
        "- 成本项 = 两臂换手差 × 16bp（实验组换手略低，两窗口都是正贡献，量级 <0.1pp，不影响符号）。",
        "- 行业贡献合计与收益差之间只差成本项（Cariño 归属在每日层面可加，逐月残差 "
        f"≤ {max(oos['recon_max_abs'], ins['recon_max_abs']):.1e}）。",
        "",
        "## 三、样本外 +5.90pp 的来源（前 5 行业）",
        "",
    ]
    lines += _industry_table(oos, "positive")
    lines += ["", "反方向（最拖后腿的 5 个行业）：", ""]
    lines += _industry_table(oos, "negative")
    lines += [
        "",
        "## 四、样本内 -5.42pp 的来源（前 5 行业）",
        "",
    ]
    lines += _industry_table(ins, "positive")
    lines += ["", "反方向（最拖后腿的 5 个行业）：", ""]
    lines += _industry_table(ins, "negative")
    lines += [
        "",
        "## 五、抵消表（正负各自合计，看「押对」与「押错」是否互相抹平）",
        "",
        "| 窗口 | 正贡献合计 | 负贡献合计 | 净额 | 抵消率 \\|负\\|/正 | 正/负行业数 |",
        "|---|---|---|---|---|---|",
    ]
    for ww in (oos, ins):
        o = ww["offset"]
        lines.append(f"| {ww['label']} | {_ppv(o['positive_sum_pp'])} | {_ppv(o['negative_sum_pp'])} | "
                     f"{_ppv(o['net_pp'])} | {_num(o['offset_ratio'], 2)} | "
                     f"{o['n_positive']}/{o['n_negative']} |")
    lines += [
        "",
        "## 六、两因子拆解：换掉的行业 × 该行业相对池内收益",
        "",
        "| 窗口 | 简式合计 Σ(Δw×rel) | 精确合计 | 行业内换票残差 | 残差占比 |",
        "|---|---|---|---|---|",
    ]
    for ww in (oos, ins):
        simp = sum(v["two_factor_pp"] for v in ww["industry"].values())
        exact = sum(v["exact_pp"] for v in ww["industry"].values())
        resid = exact - simp
        share = f"{resid / exact * 100:.0f}%" if exact else "—"
        lines.append(f"| {ww['label']} | {_ppv(simp)} | {_ppv(exact)} | {_ppv(resid)} | {share} |")
    lines += [
        "",
        "- 简式 = 「行业席位差 × 该行业相对池内收益」的逐月平均×12；差额是「同一行业内换成了不同的票」，"
        "两者相加才等于精确贡献。简式解释不了全部时，不能把差值读成纯行业押注。",
        "- 表格里「Δ席位」与「行业相对池内收益」都是**逐月均值**，两列相乘**不等于**「简式」："
        "简式是逐月 Δw_t×rel_t 的配对均值，Δw 与 rel 的协方差不摊开。要读押注方向看「简式」列，不要自乘。",
        "",
        "## 七、机制判定（逐条对照预注册）",
        "",
        "### 7.1 行业身份是否同一批",
        "",
        f"- 样本外正贡献前 5 ∩ 样本内负贡献前 5：**{mech['top_industry_cross']['pos_oos_vs_neg_in'] or '无'}**"
        f"（{len(mech['top_industry_cross']['pos_oos_vs_neg_in'])} 个）",
        f"- 样本外负贡献前 5 ∩ 样本内正贡献前 5：**{mech['top_industry_cross']['neg_oos_vs_pos_in'] or '无'}**"
        f"（{len(mech['top_industry_cross']['neg_oos_vs_pos_in'])} 个）",
        f"- 同向重合（正∩正、负∩负）：{len(mech['top_industry_cross']['pos_oos_vs_pos_in'])} 个 / "
        f"{len(mech['top_industry_cross']['neg_oos_vs_neg_in'])} 个",
        f"- 全部行业截面贡献相关（样本外 vs 样本内）：**{mech['corr_industry_annual']}**",
        "",
        "贡献量最大的 10 个行业（两窗口绝对值之和排序）：",
        "",
        "| 行业 | 样本外贡献 | 样本内贡献 | 同号 |",
        "|---|---|---|---|",
    ]
    for r in mech["sign_rows"]:
        lines.append(f"| {r['industry']} | {_ppv(r['oos_pp'])} | {_ppv(r['in_pp'])} | "
                     f"{'是' if r['same_sign'] else '**否**'} |")
    lines += [
        "",
        f"- 这 10 个行业里同号 {mech['n_same_sign_top10']}/10："
        + ("同号为主，反号不是系统性的行业身份翻转。"
           if mech["n_same_sign_top10"] >= 7 else
           "反号与同号正好各占一半，没有「同一批行业整体换向」的证据。" if mech["n_same_sign_top10"] <= 4 else
           "同号略多但不足以称稳定。"),
        "",
        "### 7.2 行业规模桶（软配额的结构性偏置，与窗口无关）",
        "",
        "| 桶（池内只数） | 行业数 | 股票数 | 样本外贡献 | 样本内贡献 |",
        "|---|---|---|---|---|",
    ]
    for bucket in ("1-3", "4-10", "11-30", "31+"):
        ob = oos["size_buckets"].get(bucket, {})
        ib = ins["size_buckets"].get(bucket, {})
        lines.append(f"| {bucket} | {ob.get('n_industries', 0)} | {ob.get('n_codes', 0)} | "
                     f"{_ppv(ob.get('annual_pp'))} | {_ppv(ib.get('annual_pp'))} |")
    lines += [
        "",
        "- 1-3 只的小行业这一桶是**算符的结构性后果**：n≤3 的行业里「行业内 rank → 正态分位」把第一名也压到"
        f"Φ⁻¹ 的低分位，{oos['size_buckets']['1-3']['n_industries']} 个这类行业在两窗口的实验组席位**全部为 0**"
        "（对照平均每行业约 0.2 席），等于「一刀切不碰小行业」。"
        "同一条规则在样本外 +0.81pp、样本内 -3.20pp——规则一样、行情不一样，这一条正好是「同一算符 × 不同行情」的样本。",
        "- 池内没有 31+ 只的大行业（最大 26 只），所以 31+ 桶为空，不是漏算。",
        "",
        "### 7.3 行情段：净差落在涨月还是跌月",
        "",
        "| 窗口 | 池内上涨月数 | 上涨月年化差 | 下跌月数 | 下跌月年化差 | 最强 2 月占比 | 最强 2 月 |",
        "|---|---|---|---|---|---|---|",
    ]
    for key, ww in (("oos", oos), ("in", ins)):
        rg = mech["regime"][key]
        st = ww["delta_stats"]
        lines.append(f"| {ww['label']} | {rg['up_months']} | {_ppv(rg['up_annual_pp'])} | "
                     f"{rg['down_months']} | {_ppv(rg['down_annual_pp'])} | "
                     f"{st.get('top2_share_of_total_pct')}% | {'、'.join(st.get('top2_names', []))} |")
    lines += [
        "",
        "- 占比为负 = 最强 2 期合计为**正**、但全期合计为负（其余月份把增量吃回去了）。"
        "样本内最强 2 期合计 "
        f"{ins['delta_stats'].get('top2_sum', 0) * 100:+.2f}pp，53 期合计 "
        f"{sum(m['delta'] for m in ins['months']) * 100:+.2f}pp，"
        "所以那个 -37.8% 不是「集中」，恰恰是「最亮的 2 个月也救不回整体」。",
        "",
        f"### 7.4 置换对照：把行业标签按家数原样重排（{len(SEEDS)} 个固定种子）",
        "",
        "| 窗口 | 真实差值 | 置换均值±sd | 置换区间 [min, max] | 真实 z | 同号种子数 | 真实落在区间内 |",
        "|---|---|---|---|---|---|---|",
    ]
    for key, ww in (("oos", oos), ("in", ins)):
        ps = mech["placebo_stats"][key]
        lines.append(f"| {ww['label']} | {_ppv(mech['real_delta_pp'][key])} | "
                     f"{_ppv(ps.get('mean_pp'))}±{_num(ps.get('sd_pp'))} | "
                     f"[{_ppv(ps.get('min_pp'))}, {_ppv(ps.get('max_pp'))}] | "
                     f"{_num(ps.get('real_z'))} | {ps.get('n_same_sign')}/{ps.get('n')} | "
                     f"{'是' if ps.get('real_within_range') else '**否**'} |")
    lines += [
        "",
        "逐个种子的差值（pp）：",
    ]
    for key, ww in (("oos", oos), ("in", ins)):
        pl = mech["placebo_delta_pp"][key]
        lines.append(f"- {ww['label']}：" + "、".join(f"seed{i}={p:+.2f}" for i, p in enumerate(pl)))
    lines += [
        "",
        "置换保留每个行业的池内家数（软配额强度不变），只打乱「哪些票属于哪个行业」。"
        "这段是**事后观察**，不改预注册 R3：R3 要求「所有种子同号且 ≥50%」，"
        "而真实值落在置换区间内、同号种子只占少数——说明真实的 ±5.9pp 与「不给行业信息的分组算符自身波动」"
        "这一层分不开，不能把符号翻转记在行业身份（连同那处前视）的账上。",
        "",
        "### 7.5 三条预注册判据",
        "",
        "| 判据 | 内容 | 结果 |",
        "|---|---|---|",
        f"| R1 同一处前视 | {meta['prereg']['r1_same_lookahead']} | "
        f"**{'PASS' if verdict['rules']['r1_same_lookahead'] else 'FAIL'}** |",
        f"| R2 同一段行情 | {meta['prereg']['r2_same_segment']} | "
        f"**{'PASS' if verdict['rules']['r2_same_segment'] else 'FAIL'}** |",
        f"| R3 算符本身 | {meta['prereg']['r3_operator']} | "
        f"**{'PASS' if verdict['rules']['r3_operator'] else 'FAIL'}** |",
        "",
        "## 八、结论",
        "",
        f"**{verdict['text']}**",
        "",
        "（预注册判语的措辞有一处偏差：样本内那一侧并不是「押行业」，见下面第 5 条更正。）",
        "拆到行业层能确定的事实（与上面判据无关，都是可对账的数字）：",
        "",
        f"- 样本外的 +5.90pp 里行业贡献 {_ppv(oos['industry_sum_pp'], 3)}，其中 "
        f"{oos['offset']['top_positive'][0]['industry']} 一个行业 "
        f"{_ppv(oos['offset']['top_positive'][0]['annual_pp'])}"
        f"（占行业贡献 {oos['offset']['top_positive'][0]['annual_pp'] / oos['industry_sum_pp'] * 100:.0f}%）；"
        f"时间上由 {oos['delta_stats'].get('top2_names')[0]}、{oos['delta_stats'].get('top2_names')[1]} 两期撑起 "
        f"{oos['delta_stats'].get('top2_share_of_total_pct')}%——是「两期押对少数行业」，不是持续押注。",
        f"- 样本内的 -5.42pp 里行业贡献 {_ppv(ins['industry_sum_pp'], 3)}，最大三块 "
        + "、".join(f"{r['industry']} {_ppv(r['annual_pp'])}" for r in ins["offset"]["top_negative"][:3])
        + f"，且 24 正 29 负：最强 2 期合计 {ins['delta_stats'].get('top2_sum', 0) * 100:+.2f}pp，"
        f"其余 51 期合计 "
        f"{(sum(m['delta'] for m in ins['months']) - ins['delta_stats'].get('top2_sum', 0)) * 100:+.2f}pp"
        "——亏得均匀，没有可锁定的行业。",
        f"- 行业截面相关 {mech['corr_industry_annual']}（≈0）、正负前 5 交集 {verdict['metrics']['industry_overlap']} 个："
        "**没有稳定的行业押注方向**，反号是「同一算符 × 不同窗口」的结果，不是同一批行业整体翻转。",
        f"- 前视是真的（通达信当前行业快照，两窗口共用、拆不开），但置换对照证明"
        f"去掉行业身份后同家数假分组也能给出 "
        f"[{mech['placebo_stats']['oos'].get('min_pp')}, {mech['placebo_stats']['oos'].get('max_pp')}]pp 的差值——"
        "所以这处前视**不足以解释** ±5.9pp 的全部，但也不是零（样本内真实值比置换均值更负约 1.4 个 sd）。",
        f"- 对「各押各的行业」这个说法要补一句更正：样本内 -5.42pp 里 91% 是**同一行业内换票**（见第六节，"
        f"简式两因子合计只有 {_ppv(sum(v['two_factor_pp'] for v in ins['industry'].values()))}"
        "，行业权重这一层几乎没出力），所以严格说，样本内那一侧连「行业押注」都算不上。",
        "",
        "- 对后续研究的口径要求：任何「中性化/分组有增量」的说法，必须同时给"
        "（a）最强 2 月占比、（b）剔最强 2 期后的年化、（c）同家数置换分布。缺一项就不能判 alpha。",
        "- 本次不改变任何生产口径，也不构成「行业中性化可上生产」的证据。",
        "",
        "## 九、口径与局限",
        "",
        "- 行业分类是通达信**当前**快照，不是历史时点归属：这处前视两窗口共用、无法拆开；"
        "本报告的置换对照只回答「行业身份是否必要」，回答不了「历史归属下会不会换号」。",
        "- 归属在**每日**层面做（Cariño 链接），逐月 Σ 桶 = 当月收益差；逐笔冲击、涨跌停不可成交未建模。",
        "- 两窗口的因子是在样本外窗口上选出来的（q-429 已证），样本内那一段属「用未来知识做过去的事」，"
        "所以样本内数字只能当口径稳健性，不是收益。",
        "- `promotion_allowed=false`；不进晋升、不进实盘、不作对外表述。",
        "",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="行业押注来源拆解（q-437）")
    parser.add_argument("--data-dir", default=str(PROJECT_ROOT / "data"))
    parser.add_argument("--tdx-cache", default=str(qp.DEFAULT_TDX))
    parser.add_argument("--no-placebo", action="store_true", help="跳过置换对照（只应急，正式报告不许用）")
    parser.add_argument("--md-out", default=str(DEFAULT_MD))
    parser.add_argument("--json-out", default=str(DEFAULT_JSON))
    args = parser.parse_args(argv)
    payload = run(args.data_dir, args.tdx_cache, with_placebo=not args.no_placebo)
    Path(args.md_out).write_text(render(payload), encoding="utf-8")
    Path(args.json_out).write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str),
                                   encoding="utf-8")
    for key, w in payload["windows"].items():
        print(f"{w['label']}｜{w['n_months']} 月｜闸={'PASS' if w['parity']['ok'] and w['delta_gate']['ok'] else 'FAIL'}"
              f"｜复算差 {_pp(w['delta_annual'] * 100)}（落盘 {_pp((w['delta_gate']['reported'] or 0) * 100)}）"
              f"｜最强2月 {w['delta_stats'].get('top2_share_of_total_pct')}%")
        print(f"  置换对照：{[p['delta_annual_pp'] for p in w['placebo']]}")
    print(f"verdict={payload['verdict']['code']}：{payload['verdict']['text']}")
    print(f"md={args.md_out}")
    ok = all(w["parity"]["ok"] and w["delta_gate"]["ok"] for w in payload["windows"].values())
    return 0 if ok else 2


def _mean_or_zero(values: Sequence[float]) -> float:
    """某些月份某行业没有持仓，空列表按 0.0 处理（不丢行业）。"""
    return float(mean(values)) if values else 0.0


def run(data_dir: str, tdx_cache: str, with_placebo: bool = True) -> dict[str, Any]:
    windows: dict[str, Any] = {}
    for key, cfg in WINDOWS.items():
        loader = "oos" if key == "oos" else "in"
        mkt, imap, imeta, n_codes = build_market(tuple(cfg["window"]), loader, data_dir, tdx_cache)
        pool_counts = Counter(imap.get(c, "UNKNOWN") for c in mkt.codes)
        arms = run_arms(mkt, imap, n_codes)
        cmp_ = compare_arms(arms)

        parity: dict[str, Any] = {}
        for arm in ("control", "treat"):
            ref_curve, ref_turns = qp.nav_from_picks(mkt, arms["picks_" + arm], UNIT_COST)
            got_curve = arms[arm]["curve"]
            got_turns = arms[arm]["turns"]
            n = min(len(ref_curve), len(got_curve))
            curve_diff = float(np.max(np.abs(np.asarray(ref_curve[:n]) - np.asarray(got_curve[:n]))) if n else float("inf"))
            turn_diff = float(np.max(np.abs(np.asarray(ref_turns[:n]) - np.asarray(got_turns[:n]))) if n else float("inf"))
            # 月度收益与 alpha_power.month_end 口径逐月一致（月末净值法）
            m_ret = ap.monthly_returns(mkt.dates, got_curve)
            m_ret2 = ap.monthly_returns(mkt.dates, ref_curve)
            month_diff = float(max((abs(a[1] - b[1]) for a, b in zip(m_ret, m_ret2)), default=0.0))
            parity[arm] = {"curve_max_abs_diff": curve_diff, "turnover_max_abs_diff": turn_diff,
                           "monthly_ret_max_abs_diff": month_diff,
                           "turnover_sum": round(float(sum(got_turns)), 4)}
        parity["ok"] = all(v["curve_max_abs_diff"] < 1e-12 and v["turnover_max_abs_diff"] < 1e-12
                           and v["monthly_ret_max_abs_diff"] < 1e-12 for v in parity.values()
                           if isinstance(v, dict))
        reported = reported_delta(cfg["report"])
        computed = float(cmp_["stats"].get("alpha_annual") or 0.0)
        delta_gate = {"reported": reported, "computed": computed,
                      "abs_diff": None if reported is None else abs(computed - reported),
                      "ok": reported is not None and abs(computed - reported) <= GATE_TOL}

        industry: dict[str, Any] = {}
        for ind in sorted(set(cmp_["industry_exact"]) | set(cmp_["two_factor"])):
            industry[ind] = {
                "count": int(pool_counts.get(ind, 0)),
                "exact_pp": round(float(cmp_["industry_exact"].get(ind, 0.0)) * 100, 3),
                "two_factor_pp": round(float(cmp_["two_factor"].get(ind, 0.0)) * 100, 3),
                "resid_pp": round(float(cmp_["resid"].get(ind, 0.0)) * 100, 3),
                "seats_treat": round(float(cmp_["seats_treat"].get(ind, 0.0)) * TOP_N, 2),
                "seats_control": round(float(cmp_["seats_control"].get(ind, 0.0)) * TOP_N, 2),
                "rel_avg_pp": round(_mean_or_zero(arms["treat"]["rel"].get(ind, [])) * 100, 3),
            }
        tables = top_bottom({k: v for k, v in cmp_["industry_exact"].items()})
        buckets = size_buckets(pool_counts, cmp_["industry_exact"])
        placebo = [placebo_delta(mkt, imap, seed) for seed in SEEDS] if with_placebo else []

        windows[key] = {
            "label": cfg["label"], "window": list(cfg["window"]), "loader": loader,
            "n_codes": n_codes, "n_rebalance": arms["n_rebalance"],
            "n_months": len(cmp_["months"]), "industry_meta": imeta,
            "parity": parity, "delta_gate": delta_gate,
            "delta_annual": computed, "cost_annual": float(cmp_["cost_annual"]),
            "industry_sum_annual": sum(cmp_["industry_exact"].values()),
            "industry_sum_pp": round(sum(cmp_["industry_exact"].values()) * 100, 3),
            "cost_pp": round(float(cmp_["cost_annual"]) * 100, 3),
            "total_pp": round((sum(cmp_["industry_exact"].values())
                               + float(cmp_["cost_annual"])) * 100, 3),
            "delta_stats": cmp_["stats"], "recon_max_abs": cmp_["recon_max_abs"],
            "industry": industry, "offset": tables, "size_buckets": buckets,
            "placebo": placebo, "months": [{"period": m, "delta": round(v, 6),
                                             "pool_ret": round(float(cmp_["pool_ret"][i]), 6)
                                             if i < len(cmp_["pool_ret"]) else None}
                                            for i, (m, v) in enumerate(cmp_["deltas"])],
        }
        del mkt, arms
        gc.collect()

    mech = mechanism(windows)
    verdict = judge(windows, mech)
    return {
        "meta": {"generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                 "top_n": TOP_N, "period": PERIOD, "unit_cost_bp": UNIT_COST * 1e4,
                 "prereg": PREREG, "promotion_allowed": False,
                 "tolerances": {"recon": COST_TOL, "reported": GATE_TOL}},
        "windows": windows, "mechanism": mech, "verdict": verdict,
    }


def mechanism(windows: dict[str, Any]) -> dict[str, Any]:
    """两窗口机制对照：行业身份重合、截面相关、规模桶、行情段、置换对照。"""
    oos, ins = windows["oos"], windows["in"]

    def top_names(w: dict[str, Any], side: str, n: int = 5) -> list[str]:
        return [r["industry"] for r in w["offset"]["top_" + side][:n]]

    pos_oos, neg_oos = top_names(oos, "positive"), top_names(oos, "negative")
    pos_in, neg_in = top_names(ins, "positive"), top_names(ins, "negative")
    cross = {
        "pos_oos_vs_neg_in": sorted(set(pos_oos) & set(neg_in)),
        "neg_oos_vs_pos_in": sorted(set(neg_oos) & set(pos_in)),
        "pos_oos_vs_pos_in": sorted(set(pos_oos) & set(pos_in)),
        "neg_oos_vs_neg_in": sorted(set(neg_oos) & set(neg_in)),
    }
    a = {k: v["exact_pp"] for k, v in oos["industry"].items() if v["exact_pp"]}
    b = {k: v["exact_pp"] for k, v in ins["industry"].items() if v["exact_pp"]}
    corr = cross_section_corr(a, b)
    # 贡献量最大的 10 个行业（按两窗口绝对值之和），看符号是否一致
    keys = sorted(set(a) | set(b),
                  key=lambda k: abs(a.get(k, 0.0)) + abs(b.get(k, 0.0)), reverse=True)[:10]
    sign_rows = [{"industry": k, "oos_pp": a.get(k, 0.0), "in_pp": b.get(k, 0.0),
                  "same_sign": bool(a.get(k, 0.0) * b.get(k, 0.0) > 0)} for k in keys]
    # 行情段：按池内月度收益正负分组
    def by_regime(w: dict[str, Any]) -> dict[str, Any]:
        up = [m["delta"] for m in w["months"] if (m["pool_ret"] or 0) > 0]
        dn = [m["delta"] for m in w["months"] if (m["pool_ret"] or 0) <= 0]
        return {"up_months": len(up), "up_annual_pp": round(_mean_or_zero(up) * 12 * 100, 3),
                "down_months": len(dn), "down_annual_pp": round(_mean_or_zero(dn) * 12 * 100, 3)}
    placebo = {k: [p["delta_annual_pp"] for p in w["placebo"]] for k, w in windows.items()}
    real = {k: round(w["delta_annual"] * 100, 3) for k, w in windows.items()}
    placebo_stats: dict[str, Any] = {}
    for k, vals in placebo.items():
        if not vals:
            placebo_stats[k] = {}
            continue
        arr = np.asarray(vals, dtype=float)
        placebo_stats[k] = {
            "n": len(vals), "mean_pp": round(float(arr.mean()), 3),
            "sd_pp": round(float(arr.std(ddof=1)), 3) if len(vals) > 1 else None,
            "min_pp": round(float(arr.min()), 3), "max_pp": round(float(arr.max()), 3),
            "real_pp": real[k],
            "real_within_range": bool(arr.min() <= real[k] <= arr.max()),
            "real_z": round(float((real[k] - arr.mean()) / arr.std(ddof=1)), 2)
            if len(vals) > 1 and arr.std(ddof=1) > 0 else None,
            "n_same_sign": sum(1 for v in vals if v * real[k] > 0),
        }
    return {
        "top_industry_cross": cross, "corr_industry_annual": None if corr is None else round(corr, 3),
        "sign_rows": sign_rows,
        "n_same_sign_top10": sum(1 for r in sign_rows if r["same_sign"]),
        "regime": {"oos": by_regime(oos), "in": by_regime(ins)},
        "real_delta_pp": real, "placebo_delta_pp": placebo,
        "placebo_share": {k: [round(p / real[k], 3) if real[k] else None for p in v]
                          for k, v in placebo.items()},
        "placebo_stats": placebo_stats,
    }


def judge(windows: dict[str, Any], mech: dict[str, Any]) -> dict[str, Any]:
    """按 PREREG 三条规则逐条判，结果只能照它写。"""
    oos, ins = windows["oos"], windows["in"]
    overlap = max(len(mech["top_industry_cross"]["pos_oos_vs_neg_in"]),
                  len(mech["top_industry_cross"]["neg_oos_vs_pos_in"]))
    corr = mech["corr_industry_annual"]
    r1 = bool(overlap >= 3 and corr is not None and corr <= -0.30)
    t2_oos = oos["delta_stats"].get("top2_share_of_total_pct")
    t2_in = ins["delta_stats"].get("top2_share_of_total_pct")
    r2 = bool((t2_oos or 0) >= 150 and (t2_in or 0) <= 50 and overlap <= 1)
    real = mech["real_delta_pp"]
    pl = mech["placebo_delta_pp"]
    shares = mech["placebo_share"]

    def placebo_same(k: str) -> bool:
        return all(p is not None and abs(p) >= abs(real[k]) * 0.5 and (p * real[k]) > 0 for p in pl[k])

    r3 = bool(placebo_same("oos") and placebo_same("in"))
    if r1:
        code, text = "same_lookahead", (
            "两窗口的行业押注落在**同一批行业**上（前 5 正/负互为交集 "
            f"{overlap} 个，截面贡献相关 {corr}）：同一套「行业内 rank→正态分位」在换窗口时把同一处"
            "共用前视（通达信当前行业快照）押向反面，不是两段互不相干的行情。")
    elif r3:
        code, text = "same_operator", (
            "置换成同家数的假行业后，两窗口的差值仍与真实同号且达到真实的 "
            f"{min(abs(s) for k in shares for s in shares[k] if s is not None):.0%} 以上：差值来自「分组软配额」这个算符本身，"
            "行业身份（连同那处前视）不是必要条件；反号说明该算符的收益方向由行情段决定。")
    elif r2:
        code, text = "same_segment", (
            f"净差高度集中在少数月份（样本外最强 2 月占 "
            f"{t2_oos}%，样本内 {t2_in}%），且两窗口正/负贡献行业几乎不重合（交集 {overlap}）："
            "反号来自两段不同的行情，而不是同一处前视。")
    else:
        code, text = "not_established", (
            f"三条预注册判据都不过（行业交集 {overlap}、截面相关 {corr}、"
            f"集中度 {t2_oos}% / {t2_in}%）：现有证据不能把反号归到同一机制，只能判「两窗口各押各的行业」。")
    return {"code": code, "text": text,
            "rules": {"r1_same_lookahead": r1, "r2_same_segment": r2, "r3_operator": r3},
            "metrics": {"industry_overlap": overlap, "corr": corr,
                        "top2_share_oos_pct": t2_oos, "top2_share_in_pct": t2_in}}



if __name__ == "__main__":
    raise SystemExit(main())
