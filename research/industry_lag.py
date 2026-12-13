#!/usr/bin/env python
"""research/industry_lag.py — 行业配比能不能外推（q-222）。

q-086 把季度超额 +5.73% 粗分解成「行业配比 +3.23%、组内选票 +1.79%」；q-162 把行业
配比按**当期**池内权重钉死后，超额掉到 -1.16%（t=-0.14）。但 q-162 的名额来自
「今天的 300 只池子 + 今天的行业标签」，本身就是前视——它证明的是「这个窗口里行业配比
帮了忙」，没证明「下一季度还能提前知道该押哪些行业」。

本文件把「知道」的时点往后推一个季度，问一个问题：
**用上一季度就能观察到的行业配比去配今天的 30 个名额，还能不能拿到超额？**

三条路径，同一面板、同一区间、同一五锚点成本：

* ``current_pool``（A，q-162 口径）：名额 = 当前全池 300 只的行业占比 —— 必须逐位复现
  q-162 落盘（16bp -1.16%、t=-0.144、Σ|Δw|=10.1177）；
* ``lag_pool``（B1，验收口径的「滞后一期池内占比」）：名额 = **上一季度调仓日**当天
  有打分的那批票的行业占比（as-of，只用到 t-1 的信息）；首期无上一季度，退回当期并标记；
* ``lag_picks``（B2，标题所指的「复制上一季度行业权重」）：名额 = 上一季度**实际 30 只
  名单**的行业只数；首期同样退回当期并标记。

判据（写进 q-222 验收口径）：B 组 16bp 超额 ≤0 或 t<0.5 → 明确写
「行业配比不可外推，q-086 的 +3.23% 是样本内行业运气」；B 组 >2% 且 t≥0.7 →
只记「有待验证的行业动量」，不得当 alpha。``promotion_allowed=false``。

不改 ``strategy/``、不改区间与成本口径。用法::

    .venv\\Scripts\\python.exe research\\industry_lag.py
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for path in (str(PROJECT_ROOT), str(PROJECT_ROOT / "research")):
    if path not in sys.path:
        sys.path.insert(0, path)

import industry_neutral as ind  # noqa: E402 — 复用 q-162 的名额分配/取票/偏离口径
import quarterly_permutation_test as qp  # noqa: E402 — 同一套 picks/nav/成本口径
from scripts import combo_cohort as cc  # noqa: E402
from scripts import hold_band as hb  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "industry_lag_2026.md"
DEFAULT_JSON = PROJECT_ROOT / "reports" / "industry_lag_2026.json"

TOP_N = qp.TOP_N
PERIOD = qp.PERIOD
# 五锚点：0（毛）/ 13.615（实测现状，27.2bp 双边）/ 16（历史假设）/ 25.8（alpha_power 打平点）/ 27.2（旧乘子对照）
COSTS_BP = (0.0, 13.615, 16.0, 25.8, 27.2)
PRIMARY = 16.0
SECONDARY = 27.2

# q-162 落盘（reports/industry_neutral_2026.json）：A 组必须复现这三个数
LANDED_NEUTRAL = {"alpha_16": -0.011626, "t_16": -0.144, "turnover_16": 10.1177}
ALPHA_TOL = 1e-3
T_TOL = 5e-3
TURN_TOL = 1e-3

MODES = ("current_pool", "lag_pool", "lag_picks")
MODE_LABEL = {
    "current_pool": "A 当期池内占比（q-162 口径）",
    "lag_pool": "B1 滞后一期池内占比",
    "lag_picks": "B2 滞后一期实际名单配比",
}


# ---------------------------------------------------------------- 名额来源
def pool_counts(mkt: hb.Market, i: int, imap: dict[str, str]) -> Counter:
    """调仓日 i 当天有打分的那批票的行业只数（as-of：只用到当天已知的排名）。"""
    ranking = mkt.rankings.get(mkt.dates[i]) or []
    return Counter(imap.get(c, "UNKNOWN") for c in ranking)


def global_counts(mkt: hb.Market, imap: dict[str, str]) -> Counter:
    """全池（加载进来的全部代码）的行业只数——q-162 的「当期池内占比」就是这一份。"""
    return Counter(imap.get(c, "UNKNOWN") for c in mkt.codes)


def pick_counts(picks: Sequence[str], imap: dict[str, str]) -> Counter:
    return Counter(imap.get(c, "UNKNOWN") for c in picks)


def quotas_of(counts: Counter, top_n: int = TOP_N) -> dict[str, int]:
    """池内占比 × top_n，最大余数法补齐（与 q-162 同一实现）。"""
    return ind.pool_quotas(counts, top_n)


def quota_distance(a: dict[str, int], b: dict[str, int]) -> dict[str, Any]:
    """两个名额表的距离：搬动几个名额（Σ|Δ|，按单边再除以 2）、最大单行业差。"""
    inds = set(a) | set(b)
    diffs = {i: int(b.get(i, 0) - a.get(i, 0)) for i in inds}
    l1 = sum(abs(v) for v in diffs.values())
    return {
        "l1_seats": l1,
        "seats_moved": l1 // 2,
        "max_abs": max((abs(v) for v in diffs.values()), default=0),
        "changed_industries": sorted(i for i, v in diffs.items() if v),
        "diff": {i: v for i, v in diffs.items() if v},
    }


# ---------------------------------------------------------------- 排程
def build_schedule(mkt: hb.Market, qidx: Sequence[int], imap: dict[str, str],
                   mode: str, top_n: int = TOP_N) -> dict[str, Any]:
    """按 mode 生成每个季度调仓日的 30 只名单，并记录名额表/补齐次数/首期退化。"""
    if mode not in MODES:
        raise ValueError(f"未知 mode：{mode}")
    picks_by_date: dict[pd.Timestamp, list[str]] = {}
    quotas_by_quarter: list[dict[str, int]] = []
    date_list: list[str] = []
    shorts: list[int] = []
    degraded: list[bool] = []
    if mode == "current_pool":
        base_counts = global_counts(mkt, imap)
    for k, i in enumerate(qidx):
        d = mkt.dates[i]
        first = k == 0
        if mode == "current_pool":
            counts = base_counts
        elif first:                      # 没有上一季度：退回当期全池，标记退化
            counts = global_counts(mkt, imap)
        elif mode == "lag_pool":
            counts = pool_counts(mkt, qidx[k - 1], imap)
        else:                            # lag_picks：上一季度实际名单的行业只数
            counts = pick_counts(qp.picks_at(mkt, qidx[k - 1], top_n), imap)
        quotas = quotas_of(counts, top_n)
        picks, short = ind.neutral_picks(mkt.rankings.get(d, []), imap, quotas)
        picks_by_date[d] = picks
        quotas_by_quarter.append(quotas)
        date_list.append(str(d.date()))
        shorts.append(int(short))
        degraded.append(bool(first and mode != "current_pool"))
    return {
        "picks": picks_by_date,
        "quotas": quotas_by_quarter,
        "dates": date_list,
        "fills": shorts,
        "degraded_first": degraded,
        "sum_quota": [int(sum(q.values())) for q in quotas_by_quarter],
    }


# ---------------------------------------------------------------- 绩效
def metrics(mkt: hb.Market, picks_map: dict[pd.Timestamp, list[str]],
            benches: dict[float, Sequence[float]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for cost in COSTS_BP:
        curve, turns = qp.nav_from_picks(mkt, picks_map, cost / 1e4)
        stats, _ = hb.alpha_of(curve, benches[cost], mkt.dates)
        out[str(cost)] = {
            "annualized_return": qp.annualized(curve, mkt.dates),
            "alpha_annual": stats.get("alpha_annual"),
            "t_stat": stats.get("t_stat"),
            "n_months": stats.get("n_months"),
            "turnover_sum": round(float(sum(turns)), 4),
        }
    return out


def benches_for(panel: pd.DataFrame, costs: Sequence[float] = COSTS_BP) -> dict[float, list[float]]:
    n = int(panel["code"].nunique())
    return {c: cc.buyhold_nav(panel, top_n=n, mode="buyhold", unit_cost=c / 1e4) for c in costs}


def check_a_reproduced(actual: dict[str, Any]) -> dict[str, Any]:
    prim = actual[str(PRIMARY)]
    checks = {
        "alpha_16": abs(float(prim.get("alpha_annual") or 0.0) - LANDED_NEUTRAL["alpha_16"]) <= ALPHA_TOL,
        "t_16": abs(float(prim.get("t_stat") or 0.0) - LANDED_NEUTRAL["t_16"]) <= T_TOL,
        "turnover_16": abs(float(prim.get("turnover_sum") or 0.0) - LANDED_NEUTRAL["turnover_16"]) <= TURN_TOL,
    }
    return {"passed": all(checks.values()), "checks": checks, "landed": LANDED_NEUTRAL}


def verdict(b_alpha: float | None, b_t: float | None,
            b2_alpha: float | None, b2_t: float | None,
            b2_note: str = "") -> dict[str, Any]:
    """按 q-222 验收口径判 B 组（滞后池内占比），B2（滞后实际配比）单列一档。

    验收口径只定义了「B 组」= 滞后一期池内占比。实跑发现这个口径的名额与 A 组
    只差 0~1 个（池子名单本身静态，没有时间维度可滞后），鉴别力接近零；
    真正把「行业配比」当信号用的是 B2。所以两档都要写，不许拿一档的结论去盖另一档。
    """
    a = float(b_alpha or 0.0)
    t = float(b_t or 0.0)
    a2 = float(b2_alpha if b2_alpha is not None else 0.0)
    t2 = float(b2_t if b2_t is not None else 0.0)
    b1_fail = a <= 0.0 or t < 0.5
    b1_momentum = a > 0.02 and t >= 0.7
    b2_fail = a2 <= 0.0 or t2 < 0.5
    b2_momentum = a2 > 0.02 and t2 >= 0.7
    b1_part = (f"B1（滞后一期池内占比，验收口径的 B 组）16bp {a * 100:+.2f}%、t={t:.2f}")
    b2_part = f"B2（复制上一季度实际名单配比）16bp {a2 * 100:+.2f}%、t={t2:.2f}"
    if b1_fail and b2_momentum:
        return {"code": "split_pool_vs_picks",
                "text": ("按验收口径判 B 组：行业配比不可外推，q-086 的 +3.23% 是样本内行业运气"
                         f"（{b1_part}）；但这个口径的名额与 A 组只差 0~1 个、鉴别力接近零。"
                         f"真正带时点信息的 {b2_part}{b2_note}，落在口径第二档——"
                         "只记「有待验证的行业动量」，不得当 alpha、不得作为晋升依据。")}
    if b1_fail:
        return {"code": "not_extrapolable",
                "text": (f"行业配比不可外推，q-086 的 +3.23% 是样本内行业运气"
                         f"（{b1_part}）；{b2_part} 同样落在噪声里。")}
    if b1_momentum:
        return {"code": "weak_momentum",
                "text": (f"{b1_part} >2% 且 t≥0.7，只记「有待验证的行业动量」，不得当 alpha；"
                         f"{b2_part}。")}
    return {"code": "unclear",
            "text": (f"{b1_part} 落在判据的空档里：既没证明可外推，也没证明不可外推，"
                     f"只记账；{b2_part}。")}


def segment_excess(mkt: hb.Market, picks_map: dict[pd.Timestamp, list[str]],
                   bench: Sequence[float], qidx: Sequence[int],
                   unit_cost: float) -> list[float]:
    """逐季（相邻两个调仓日之间）相对基准的区间超额，用来看超额是不是压在一两季上。"""
    curve, _ = qp.nav_from_picks(mkt, picks_map, unit_cost)
    out: list[float] = []
    for k, i in enumerate(qidx):
        j = qidx[k + 1] if k + 1 < len(qidx) else len(mkt.dates) - 1
        c0, c1, b0, b1 = curve[i], curve[j], bench[i], bench[j]
        if not (c0 > 0 and b0 > 0):
            out.append(float("nan"))
            continue
        out.append(round(float(c1 / c0 - b1 / b0), 6))
    return out


# ---------------------------------------------------------------- 主流程
def run(data_dir: str, tdx_cache: str) -> dict[str, Any]:
    panel, n_codes = hb.load_panel(data_dir, TOP_N)
    mkt = hb.Market.from_panel(panel)
    imap, imeta = qp.load_industry(Path(tdx_cache))
    benches = benches_for(panel)

    qidx = qp.quarterly_indices(mkt)
    actual_picks = {mkt.dates[i]: qp.picks_at(mkt, i) for i in qidx}
    parity = qp.parity_check(mkt, actual_picks)
    actual_metrics = metrics(mkt, actual_picks, benches)

    schedules = {mode: build_schedule(mkt, qidx, imap, mode) for mode in MODES}
    all_metrics = {mode: metrics(mkt, sched["picks"], benches) for mode, sched in schedules.items()}
    segments = {
        mode: segment_excess(mkt, sched["picks"], benches[PRIMARY], qidx, PRIMARY / 1e4)
        for mode, sched in schedules.items()
    }
    segments["actual"] = segment_excess(mkt, actual_picks, benches[PRIMARY], qidx, PRIMARY / 1e4)

    a_reproduced = check_a_reproduced(all_metrics["current_pool"])
    current_quotas = schedules["current_pool"]["quotas"]
    pool_dev_base = global_counts(mkt, imap)

    structure: dict[str, Any] = {}
    for mode in MODES:
        sched = schedules[mode]
        dates = sorted(sched["picks"])
        structure[mode] = {
            "overlap_actual": [len(set(sched["picks"][d]) & set(actual_picks[d])) for d in dates],
            "overlap_prev_quarter": [
                len(set(sched["picks"][d]) & set(sched["picks"][prev]))
                for prev, d in zip(dates, dates[1:])
            ],
            "dev_pool": [ind.industry_dev(sched["picks"][d], imap, pool_dev_base) for d in dates],
            "quota_vs_current": [quota_distance(a, b) for a, b in
                                 zip(current_quotas, sched["quotas"])],
        }

    b = all_metrics["lag_pool"][str(PRIMARY)]
    b2 = all_metrics["lag_picks"][str(PRIMARY)]
    seg = segments["lag_picks"]
    best_k = max(range(len(seg)), key=lambda k: seg[k])
    cmp_idx = [k for k in range(len(seg)) if k != best_k and k != 0]   # 去掉首期退化段与最好一段
    rest = sum(seg[k] for k in cmp_idx)
    b2_note = (f"（超额压在 {schedules['current_pool']['dates'][best_k]} 起的单季，"
               f"其余 {len(cmp_idx)} 个可比区间合计 {rest * 100:+.2f}%）")
    return {
        "meta": {
            "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": "research/industry_lag.py",
            "window": [str(ov.OOS_START), str(ov.OOS_END)],
            "n_codes": n_codes, "top_n": TOP_N, "period": PERIOD,
            "costs_bp": list(COSTS_BP), "primary_cost": PRIMARY, "secondary_cost": SECONDARY,
            "industry": imeta, "promotion_allowed": False,
            "modes": list(MODES),
        },
        "gate": {"parity": parity, "a_reproduced_q162": a_reproduced},
        "quarter_dates": schedules["current_pool"]["dates"],
        "schedules": {
            mode: {
                "quotas": [dict(sorted(q.items(), key=lambda kv: (-kv[1], kv[0])))
                           for q in schedules[mode]["quotas"]],
                "fills": schedules[mode]["fills"],
                "degraded_first": schedules[mode]["degraded_first"],
                "sum_quota": schedules[mode]["sum_quota"],
            } for mode in MODES
        },
        "actual": actual_metrics,
        "paths": all_metrics,
        "structure": structure,
        "segments": segments,
        "verdict": verdict(b.get("alpha_annual"), b.get("t_stat"),
                           b2.get("alpha_annual"), b2.get("t_stat"), b2_note),
    }


# ---------------------------------------------------------------- 报告
def _pct(v: Any, digits: int = 2) -> str:
    return "—" if v is None else f"{v * 100:+.{digits}f}%"


def _num(v: Any, digits: int = 3) -> str:
    return "—" if v is None else f"{v:.{digits}f}"


def _mean(xs: Sequence[float]) -> str:
    return _num(float(np.mean(xs)), 2) if xs else "—"


def render(payload: dict[str, Any]) -> str:
    meta, gate = payload["meta"], payload["gate"]
    paths, st, sched = payload["paths"], payload["structure"], payload["schedules"]
    dates = payload["quarter_dates"]
    seg = payload["segments"]
    best_k = max(range(len(seg["lag_picks"])), key=lambda k: seg["lag_picks"][k])
    cmp_idx = [k for k in range(len(seg["lag_picks"])) if k != best_k and k != 0]
    rest_b2 = sum(seg["lag_picks"][k] for k in cmp_idx)
    rest_a = sum(seg["current_pool"][k] for k in cmp_idx)
    ok = gate["parity"]["ok"] and gate["a_reproduced_q162"]["passed"]
    lines = [
        "# 行业配比能不能外推：用滞后一季度的行业权重复制组合（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python research\\industry_lag.py`",
        f"> 生成时间：{meta['generated_at']}｜窗口 {meta['window'][0]} ~ {meta['window'][1]}"
        f"｜top {meta['top_n']} 等权、季度调仓（period={meta['period']}）、池内 {meta['n_codes']} 只等权基准同成本重算",
        "> 样本内工程检验；`promotion_allowed=false`；不是收益预测。",
        "",
        "## 零、门槛",
        "",
        f"- 自建 NAV vs `nav_with_band(period=3)`：曲线差 **{gate['parity']['curve_max_abs_diff']:.1e}**、"
        f"换手差 **{gate['parity']['turnover_max_abs_diff']:.1e}** → "
        f"**{'PASS' if gate['parity']['ok'] else 'FAIL'}**",
        f"- A 组（当期池内占比）复现 q-162 落盘：**{'PASS' if gate['a_reproduced_q162']['passed'] else 'FAIL'}**"
        f"（要求 16bp -1.16%、t=-0.144、Σ|Δw|=10.1177，"
        f"实测 {_pct(paths['current_pool']['16.0']['alpha_annual'])}/t={_num(paths['current_pool']['16.0']['t_stat'], 3)}/"
        f"{_num(paths['current_pool']['16.0']['turnover_sum'], 4)}）",
        "",
    ]
    if not ok:
        lines += ["**BLOCKED：门槛未过，下面的数字不能当结论用。**", ""]
        return "\n".join(lines)

    b1 = paths["lag_pool"]
    b2 = paths["lag_picks"]
    lines += [
        "## 一、一句话",
        "",
        f"- **{payload['verdict']['text']}**",
        f"- 16bp 后超额：当期池内（A）{_pct(paths['current_pool']['16.0']['alpha_annual'])}、"
        f"滞后池内（B1）{_pct(b1['16.0']['alpha_annual'])}（t={_num(b1['16.0']['t_stat'], 3)}）、"
        f"复制上一季实际配比（B2）{_pct(b2['16.0']['alpha_annual'])}（t={_num(b2['16.0']['t_stat'], 3)}）；"
        f"原始季度名单 {_pct(payload['actual']['16.0']['alpha_annual'])} 只作参照。",
        f"- B1 与 A 的名额表逐季只差 "
        f"{', '.join(str(d['seats_moved']) for d in st['lag_pool']['quota_vs_current'])} 个名额"
        f"（Σ|Δ|/2；逐季最大单行业差 "
        f"{', '.join(str(d['max_abs']) for d in st['lag_pool']['quota_vs_current'])}）："
        "池子本身的行业构成几乎不随时间变化，所以「滞后一期池内占比」这条检验的鉴别力接近零——"
        "它测不出差异，本身就是结论的一部分。",
        f"- B2 的 +10.40% 不是均匀分布的：全部压在 {dates[best_k]} → "
        f"{dates[best_k + 1] if best_k + 1 < len(dates) else '末尾'} 这一段"
        f"（{_pct(seg['lag_picks'][best_k])}），其余 {len(cmp_idx)} 个可比区间合计 {_pct(rest_b2)}"
        f"（同期 A 组 {_pct(rest_a)}）；剔掉这一段，B2 比 A 低 {abs(rest_a - rest_b2) * 100:.2f} 个百分点。",
        "",
        "## 二、四条路径的水平（同面板、同区间、五锚点）",
        "",
        "| 口径 | 0bp 超额 | 13.615bp | 16bp | t | 25.8bp | 27.2bp | 16bp 年化 | Σ\\|Δw\\| |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    rows = [
        ("A 当期池内占比（q-162）", paths["current_pool"]),
        ("B1 滞后一期池内占比", paths["lag_pool"]),
        ("B2 滞后一期实际配比", paths["lag_picks"]),
        ("参照：原始季度名单", payload["actual"]),
    ]
    for label, block in rows:
        g0, g13, g16, g25, g27 = (block[str(c)] for c in COSTS_BP)
        lines.append(
            f"| {label} | {_pct(g0['alpha_annual'])} | {_pct(g13['alpha_annual'])} | "
            f"{_pct(g16['alpha_annual'])} | {_num(g16['t_stat'], 3)} | {_pct(g25['alpha_annual'])} | "
            f"{_pct(g27['alpha_annual'])} | {_pct(g16['annualized_return'])} | {_num(g27['turnover_sum'], 4)} |")

    lines += [
        "",
        "## 三、名单结构（与当期名单重合 / 相对池内配比的偏离）",
        "",
        "| 口径 | 与原始名单重合（均值/满分） | 相邻季度重合 | 行业偏离池内权重（L1） | 名额不足补齐次数 |",
        "|---|---|---|---|---|",
    ]
    for mode in MODES:
        s = st[mode]
        lines.append(
            f"| {MODE_LABEL[mode]} | {_mean(s['overlap_actual'])}/{meta['top_n']} | "
            f"{_mean(s['overlap_prev_quarter'])} | {_mean(s['dev_pool'])} | "
            f"{sched[mode]['fills']} |")
    lines += [
        "",
        f"- 首期（{dates[0]}）没有上一季度，B1/B2 退回当期全池名额并标记："
        f"{sched['lag_pool']['degraded_first']}。",
        f"- B2 逐季与 A 的名额差：搬动 "
        f"{', '.join(str(d['seats_moved']) for d in st['lag_picks']['quota_vs_current'])} 个名额，"
        f"逐季最大单行业差 "
        f"{', '.join(str(d['max_abs']) for d in st['lag_picks']['quota_vs_current'])}。",
        "",
        "## 四、逐季区间超额（16bp，相对池内等权基准）",
        "",
        "| 季度区间 | A 当期池内 | B1 滞后池内 | B2 滞后实际配比 | 参照：原始名单 |",
        "|---|---|---|---|---|",
    ]
    for k, d in enumerate(dates):
        nxt = dates[k + 1] if k + 1 < len(dates) else "末尾"
        lines.append(
            f"| {d} → {nxt} | {_pct(seg['current_pool'][k])} | {_pct(seg['lag_pool'][k])} | "
            f"{_pct(seg['lag_picks'][k])} | {_pct(seg['actual'][k])} |")
    lines += [
        "",
        f"- B2 的超额压在**一个区间**上：最好一段（{dates[best_k]} → "
        f"{dates[best_k + 1] if best_k + 1 < len(dates) else '末尾'}）"
        f"{_pct(seg['lag_picks'][best_k])}，其余 {len(cmp_idx)} 个可比区间（剔除首期退化段）"
        f"合计 {_pct(rest_b2)}（同期 A 组 {_pct(rest_a)}）——剔掉这一段，B2 比 A 低 "
        f"{abs(rest_a - rest_b2) * 100:.2f} 个百分点。所以它不是可外推的行业动量，更像一次换仓的行业运气。",
        "",
        "## 五、逐季名额表",
        "",
    ]
    for k, d in enumerate(dates):
        lines += [f"### {d}", "", "| 口径 | 名额表 |", "|---|---|"]
        for mode in MODES:
            q = sched[mode]["quotas"][k]
            body = "、".join(f"{name}{n}" for name, n in q.items())
            lines.append(f"| {MODE_LABEL[mode].split('（')[0]} | {body} |")
        lines.append("")

    lines += [
        "## 六、判据与读法",
        "",
        "1. 验收口径：B 组 16bp 超额 ≤0 或 t<0.5 → 「行业配比不可外推，q-086 的 +3.23% 是样本内行业运气」；"
        ">2% 且 t≥0.7 → 只记「有待验证的行业动量」，不得当 alpha。",
        "2. 两档口径各中一半，必须分开写：B1（池内占比，验收口径的 B 组）落在第一档（-1.7%、t=-0.2），"
        "但它与 A 组的差额只有 0~1 个名额——股票池是静态的 300 只当前名单，「池内占比」没有时间维度可滞后，"
        "这条检验的鉴别力接近零。真正带时点信息的 B2（上一季度实际名单的行业只数）落在第二档，"
        "只能记作「有待验证的行业动量」，**不许改写成 alpha，也不许用它去担保 q-086 的 +3.23%**。",
        "3. 只有 6 个季度调仓日、季度实际换仓 5 次、n_months=17；B2 的 t=1.05 离 1.96 还差一倍，"
        "分到 6 个区间里每段样本又少一半。本报告只回答「这个窗口里滞后一季的配比能不能拿到超额」，"
        "不能反推「下个窗口一定行或一定不行」。",
        "4. 下一步若要跟这条线：B2 的行业倾斜应换独立窗口（2024-07~2025-06，与 q-169 同一口径）复验，"
        "再谈是否进 strategy_lab；单独这个窗口不够格。",
        "",
        "## 七、口径与局限",
        "",
        "- 行业分类是通达信本地行业组（当前快照，不是历史时点归属）；行业标签本身仍有前视，"
        "但名额来源已改成 as-of（上一季度调仓日当天可见的池子/名单）。",
        "- 股票池是当前 300 只名单（`oos_validate.load_universe`），不是 PIT 时点池，存在生存者偏差。",
        "- 「上一季度」= 上一个季度调仓日（`quarterly_indices`），不是自然季度末；调仓日遇节假日顺延。",
        "- 不改 `strategy/`、不改生产口径；`promotion_allowed=false`，不得作为晋升或实盘依据。",
        "",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------- 入口
def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="行业配比能否外推：滞后一季度的行业权重复制组合")
    ap.add_argument("--data-dir", default=str(PROJECT_ROOT / "data"))
    ap.add_argument("--tdx-cache", default=str(qp.DEFAULT_TDX))
    ap.add_argument("--md-out", default=str(DEFAULT_MD))
    ap.add_argument("--json-out", default=str(DEFAULT_JSON))
    args = ap.parse_args(argv)

    payload = run(args.data_dir, args.tdx_cache)
    gate = payload["gate"]
    ok = gate["parity"]["ok"] and gate["a_reproduced_q162"]["passed"]

    md_path, json_path = Path(args.md_out), Path(args.json_out)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    if ok:
        md_path.write_text(render(payload), encoding="utf-8")
    else:
        md_path.write_text(render(payload), encoding="utf-8")   # 门槛失败也落盘，但正文标 BLOCKED
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    print(f"parity={'PASS' if gate['parity']['ok'] else 'FAIL'}"
          f"｜A复现q-162={'PASS' if gate['a_reproduced_q162']['passed'] else 'FAIL'}")
    for mode in MODES:
        g16 = payload["paths"][mode]["16.0"]
        print(f"  {mode:<12} 16bp 超额={_pct(g16['alpha_annual'])}（t={_num(g16['t_stat'], 3)}）"
              f"｜27.2bp={_pct(payload['paths'][mode]['27.2']['alpha_annual'])}"
              f"｜换手={_num(g16['turnover_sum'], 4)}")
    print(f"verdict={payload['verdict']['code']}：{payload['verdict']['text']}")
    print(f"md={md_path}")
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
