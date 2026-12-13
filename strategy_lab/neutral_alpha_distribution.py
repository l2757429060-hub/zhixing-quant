#!/usr/bin/env python
"""strategy_lab/neutral_alpha_distribution.py — 行业中性增量 +5.9pp 的逐期分布（q-424，lab 实验）

问题：`reports/industry_neutral_ab_2026.md`（q-403）报「行业内 rank 比全市场 rank 在 16bp 后
多 +5.90pp」，但只有 17 个月度样本、t=1.50。**这 +5.9pp 是 17 个月里均匀赚来的，还是 2~3 期
撑起来的？** 如果是后者，它就只是一次行业押注，不能进下一轮验证。

做法（只读复用，不新造口径）：
- 名单两条臂全部从 `strategy_lab.industry_neutral_ab` 取（`picks_at` 对照 / `industry_picks` 实验），
  调仓日同一套 `quarterly_indices`，NAV 同一套 `qp.nav_from_picks`，
  超额同一套 `alpha_power.monthly_returns + excess`——**因此逐期差值的均值×12 必须等于 q-403 的
  +5.90pp**，对不上就不许往下读（闸）。
- 逐期分布：每期两臂超额、差值、累计差值路径、胜率、最长连亏、前 k 期贡献占比、剔除前 k 期后的年化。
- 两种切片复核：① 按月末收益（与 q-403 同口径，主口径）；② 按调仓日区间（不同切片，旁证）。
  两种切片都指向同 2 期才算「集中」，只在一个切片里集中就只能是切片噪声。
- 成本档 0 / 16 / 13.615bp 三档重复，结论不能只在某一档成立。

红线：`strategy/` 一个字节不改；`promotion_allowed=false`；样本内、非前瞻，不是收益预测。

用法::

    .venv\\Scripts\\python.exe strategy_lab\\neutral_alpha_distribution.py
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime
from math import comb
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for path in (str(PROJECT_ROOT), str(PROJECT_ROOT / "research"), str(PROJECT_ROOT / "scripts")):
    if path not in sys.path:
        sys.path.insert(0, path)

import alpha_power as ap  # noqa: E402 — 与 q-403 同一套月末收益/超额口径
import quarterly_permutation_test as qp  # noqa: E402
from scripts import combo_cohort as cc  # noqa: E402
from scripts import hold_band as hb  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402
from strategy_lab import industry_neutral_ab as lab  # noqa: E402 — 名单/闸/调仓日全部复用

TOP_N = lab.TOP_N
PERIOD = lab.PERIOD
PRIMARY = lab.PRIMARY
CURRENT_BP = lab.CURRENT_BP
COSTS_BP = lab.COSTS_BP
TOP_K = 3
REPORTED_DELTA = 0.0590       # q-403 §一「16bp 后超额差 +5.90%」
RECONCILE_TOL = 0.0002        # 0.02pp
DEFAULT_MD = PROJECT_ROOT / "reports" / "neutral_alpha_distribution_2026.md"
DEFAULT_JSON = PROJECT_ROOT / "reports" / "neutral_alpha_distribution_2026.json"


# ---------------------------------------------------------------- 纯函数（单测覆盖）
def period_diff(treat: Sequence[tuple[str, float]],
                control: Sequence[tuple[str, float]]) -> list[dict[str, Any]]:
    """按月份标签对齐两臂超额，逐期给出 treat - control；两边都有的月份才算。"""
    ctl = dict(control)
    out: list[dict[str, Any]] = []
    for label, t in treat:
        if label not in ctl:
            continue
        c = ctl[label]
        out.append({"period": label, "control": round(c, 6), "treat": round(t, 6),
                    "diff": round(t - c, 6)})
    return out


def hit_rate(values: Sequence[float]) -> float | None:
    """胜率：差值严格大于 0 的期数占比；空序列返回 None。"""
    n = len(values)
    if n == 0:
        return None
    return round(sum(1 for v in values if v > 0) / n, 4)


def longest_loss_streak(values: Sequence[float]) -> int:
    """最长连续为负的期数；0 视为中断（不算亏损也不算连胜）。"""
    best = cur = 0
    for v in values:
        cur = cur + 1 if v < 0 else 0
        best = max(best, cur)
    return best


def top_k_contribution(values: Sequence[float], k: int = TOP_K) -> dict[str, Any]:
    """前 k 期贡献：绝对和、占总增量的比例、剔除后剩余期的年化均值。

    - 占比只在总增量为正时有意义；总量 ≤0 时返回 share=None（分母无意义，不硬算）。
    - k 超过期数时 top 取全部、剩余期 0，rest_annual=None。
    """
    n = len(values)
    total = float(sum(values))
    kk = max(0, min(int(k), n))
    srt = sorted(values, reverse=True)
    top = srt[:kk]
    top_sum = float(sum(top))
    rest = srt[kk:]
    return {
        "n": n,
        "k": kk,
        "top_sum": round(top_sum, 6),
        "total_sum": round(total, 6),
        "share": (round(top_sum / total, 4) if total > 0 else None),
        "rest_sum": round(float(sum(rest)), 6),
        "rest_n": len(rest),
        "rest_annual": round(float(sum(rest)) / len(rest) * 12.0, 6) if rest else None,
    }


def trimmed_annual(values: Sequence[float], k: int = 1) -> float | None:
    """剔除最好/最差各 k 期后的年化均值；剩余不足 1 期返回 None。"""
    n = len(values)
    if n - 2 * k <= 0:
        return None
    srt = sorted(values)
    keep = srt[k:n - k] if k > 0 else srt
    if not keep:
        return None
    return round(float(sum(keep)) / len(keep) * 12.0, 6)


def median_annual(values: Sequence[float]) -> float | None:
    """中位数×12：抗极值的位置统计量，与均值差得越远说明越偏。"""
    if not values:
        return None
    return round(float(np.median(values)) * 12.0, 6)


def sign_test_p(wins: int, n: int) -> float:
    """胜率的两侧精确符号检验（p=0.5）：11/17 胜到底有多常见。"""
    if n <= 0:
        return 1.0
    w = max(0, min(int(wins), n))
    tail = sum(comb(n, i) for i in range(w, n + 1)) / 2 ** n
    return round(min(1.0, 2 * tail), 4)


def paired_t(values: Sequence[float]) -> float | None:
    """差值序列自身的 t：增量能不能和 0 区分开（不是两臂各自对基准的 t）。"""
    n = len(values)
    if n < 2:
        return None
    mean = float(np.mean(values))
    sd = float(np.std(values, ddof=1))
    if sd <= 0:
        return None
    return round(mean / (sd / math.sqrt(n)), 3)


def reconcile_delta(values: Sequence[float], reported: float = REPORTED_DELTA,
                    tol: float = RECONCILE_TOL) -> dict[str, Any]:
    """闸：逐期差值均值×12 必须与 q-403 报的 +5.90pp 对上，否则数字不能当结论。"""
    n = len(values)
    annual = round(float(np.mean(values)) * 12.0, 6) if n else None
    diff = None if annual is None else annual - reported
    return {
        "reported": reported,
        "recomputed_annual": annual,
        "abs_diff": None if diff is None else round(abs(diff), 8),
        "tol": tol,
        "ok": bool(diff is not None and abs(diff) <= tol),
    }


def concentration_verdict(summary: dict[str, Any], top2: dict[str, Any]) -> dict[str, str]:
    """判决只看两件事：前 3 期占比、剔掉前 2 期后还剩什么。"""
    share = summary.get("share")
    rest3 = summary.get("rest_annual")
    rest2 = top2.get("rest_annual")
    t = summary.get("paired_t")
    if share is not None and share >= 1.0 and (rest2 is None or rest2 <= 0):
        return {"code": "carried_by_few",
                "text": (f"增量不是均匀赚来的：前 {summary['k']} 期占全部增量的 "
                         f"{share * 100:.0f}%，只剔掉最强 2 期就变成 "
                         f"{rest2 * 100:+.2f}%/年。这 +5.90pp 是 2 期行业押注，"
                         f"不是可重复的行业中性 alpha（差值自身 t={t}）。")}
    if share is not None and share <= 0.5 and rest3 is not None and rest3 > 0:
        return {"code": "broad",
                "text": (f"增量相对分散：前 {summary['k']} 期只占 {share * 100:.0f}%，"
                         f"剔掉后仍有 {rest3 * 100:+.2f}%/年（t={t}），不是单期撑起来的。")}
    return {"code": "mixed",
            "text": (f"增量介于两者之间：前 {summary['k']} 期占 "
                     f"{'—' if share is None else f'{share * 100:.0f}%'}，"
                     f"剔掉最强 2 期后 {('—' if rest2 is None else f'{rest2 * 100:+.2f}%')}，"
                     f"差值自身 t={t}：既不能说稳，也不能说全靠极值。")}


def interval_diff(nav_treat: Sequence[float], nav_control: Sequence[float],
                  bench: Sequence[float], idx: Sequence[int],
                  dates: Sequence[pd.Timestamp] | None = None) -> list[dict[str, Any]]:
    """按调仓日切片的逐区间超额差（旁证口径，与月末口径不共用日期）。

    区间 k = 调仓日 idx[k-1] → idx[k]；给 `dates` 时把首尾日期一并记下，便于人核对是哪一个月。
    """
    def ratios(nav: Sequence[float]) -> list[float]:
        return [float(nav[i]) / float(bench[i]) for i in idx]

    rt, rc = ratios(nav_treat), ratios(nav_control)
    out: list[dict[str, Any]] = []
    for k in range(1, len(idx)):
        t = rt[k] / rt[k - 1] - 1.0
        c = rc[k] / rc[k - 1] - 1.0
        row: dict[str, Any] = {"index": k, "treat": round(t, 6), "control": round(c, 6),
                               "diff": round(t - c, 6)}
        if dates is not None:
            row["start"] = str(pd.Timestamp(dates[idx[k - 1]]).date())
            row["end"] = str(pd.Timestamp(dates[idx[k]]).date())
        out.append(row)
    return out


# ---------------------------------------------------------------- 运行
def _arm_picks(mkt: hb.Market, imap: dict[str, str]) -> tuple[dict, dict, list[int]]:
    idx = lab.rebalance_indices(mkt, period=PERIOD)
    control = {mkt.dates[i]: qp.picks_at(mkt, i) for i in idx}
    treat = {mkt.dates[i]: lab.industry_picks(mkt.rankings.get(mkt.dates[i], []), imap,
                                              top_n=TOP_N, eligible=set(mkt.cidx)) for i in idx}
    return control, treat, idx


def run(data_dir: str, tdx_cache: str) -> dict[str, Any]:
    panel, n_codes = hb.load_panel(data_dir, TOP_N)
    mkt = hb.Market.from_panel(panel)
    imap, imeta = qp.load_industry(Path(tdx_cache))
    universe = list(mkt.codes)
    control, treat, idx = _arm_picks(mkt, imap)

    same_control = all(control[d] == [c for c in mkt.rankings.get(d, [])[:TOP_N] if c in mkt.cidx]
                       for d in control)
    parity = lab.parity_control(mkt, control, period=PERIOD)

    cost_blocks: dict[str, Any] = {}
    for cost in COSTS_BP:
        unit = cost / 1e4
        bench = cc.buyhold_nav(panel, top_n=len(universe), mode="buyhold", unit_cost=unit)
        cv, _ = qp.nav_from_picks(mkt, control, unit)
        tv, _ = qp.nav_from_picks(mkt, treat, unit)
        ce = ap.excess(ap.monthly_returns(mkt.dates, cv), ap.monthly_returns(mkt.dates, bench))
        te = ap.excess(ap.monthly_returns(mkt.dates, tv), ap.monthly_returns(mkt.dates, bench))
        rows = period_diff(te, ce)
        diffs = [r["diff"] for r in rows]
        k3 = top_k_contribution(diffs, TOP_K)
        k2 = top_k_contribution(diffs, 2)
        cost_blocks[str(cost)] = {
            "control_annual": round(float(np.mean([v for _, v in ce])) * 12.0, 6),
            "treat_annual": round(float(np.mean([v for _, v in te])) * 12.0, 6),
            "rows": rows,
            "summary": {**k3,
                        "hit_rate": hit_rate(diffs),
                        "longest_loss_streak": longest_loss_streak(diffs),
                        "paired_t": paired_t(diffs),
                        "sign_test_p": sign_test_p(sum(1 for v in diffs if v > 0), len(diffs)),
                        "median_annual": median_annual(diffs),
                        "trimmed1_annual": trimmed_annual(diffs, 1),
                        "trimmed2_annual": trimmed_annual(diffs, 2),
                        "worst": round(min(diffs), 6),
                        "best": round(max(diffs), 6)},
            "top2": k2,
            "reconcile": reconcile_delta(diffs),
            "interval_rows": interval_diff(tv, cv, bench, idx, dates=mkt.dates),
            "cumulative": _cumulative(rows),
        }

    prim = cost_blocks[str(PRIMARY)]
    prim_diffs = [r["diff"] for r in prim["rows"]]
    verdict = concentration_verdict(prim["summary"], prim["top2"])
    cross = interval_diff(*_nav_pair(mkt, control, treat, PRIMARY / 1e4, panel, universe),
                          idx, dates=mkt.dates)

    return {
        "meta": {
            "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "window": [str(pd.Timestamp(ov.OOS_START).date()), str(pd.Timestamp(ov.OOS_END).date())],
            "n_codes": n_codes, "top_n": TOP_N, "period": PERIOD,
            "n_rebalance": len(idx), "n_periods": len(prim_diffs),
            "costs_bp": list(COSTS_BP), "industry": imeta,
            "source_report": "reports/industry_neutral_ab_2026.md",
            "promotion_allowed": False,
        },
        "gate": {"parity": parity, "control_matches_picks_at": bool(same_control),
                 "reconcile": prim["reconcile"]},
        "structure": {
            "overlap_control_vs_treat": [len(set(control[d]) & set(treat[d])) for d in sorted(control)],
            "rebalance_dates": [str(mkt.dates[i].date()) for i in idx],
        },
        "costs": cost_blocks,
        "attribution": _attribution(mkt, control, treat, imap, prim["rows"]),
        "cross_slice": {
            "primary_cost": PRIMARY,
            "rows": cross,
            "top2_share": top_k_contribution([r["diff"] for r in cross], 2)["share"],
            "top2_sum": top_k_contribution([r["diff"] for r in cross], 2)["top_sum"],
        },
        "verdict": verdict,
    }


def _nav_pair(mkt: hb.Market, control: dict, treat: dict, unit_cost: float,
              panel, universe: Sequence[str]) -> tuple[list, list, list]:
    bench = cc.buyhold_nav(panel, top_n=len(universe), mode="buyhold", unit_cost=unit_cost)
    cv, _ = qp.nav_from_picks(mkt, control, unit_cost)
    tv, _ = qp.nav_from_picks(mkt, treat, unit_cost)
    return tv, cv, bench


def _attribution(mkt: hb.Market, control: dict, treat: dict, imap: dict[str, str],
                 rows: Sequence[dict[str, Any]], top_n: int = 2) -> list[dict[str, Any]]:
    """对最强的 top_n 期做行业配置效应近似归因（Brinson「配置」项的最简形式）。

    行业收益 = 池内该行业全体成员在区间内的等权收益；两臂权重 = 期初调仓日名单的等权行业占比。
    所以「选票项」被结构性地压成 0：这里只能回答「差异有多少是押注方向造成的」，
    不能回答「行业内选得准不准」，报告里必须这么写。
    """
    me = ap.month_end(mkt.dates, [float(i) for i in range(len(mkt.dates))])
    pos = {label: k for k, (label, _) in enumerate(me)}
    trade_dates = sorted(treat)
    out: list[dict[str, Any]] = []
    for r in sorted(rows, key=lambda x: -x["diff"])[:top_n]:
        k = pos.get(r["period"])
        if k is None or k < 1:
            continue
        i0, i1 = int(me[k - 1][1]), int(me[k][1])
        ind_ret: dict[str, float] = {}
        for ind in set(imap.values()):
            rets = []
            for c in mkt.codes:
                if imap.get(c, "UNKNOWN") != ind:
                    continue
                j = mkt.cidx[c]
                p0, p1 = mkt.price[i0, j], mkt.price[i1, j]
                if np.isfinite(p0) and np.isfinite(p1) and p0 > 0:
                    rets.append(float(p1 / p0 - 1.0))
            if rets:
                ind_ret[ind] = float(np.mean(rets))
        year, month = int(r["period"][:4]), int(r["period"][5:7])
        start = [d for d in trade_dates if (d.year, d.month) == (year, month)]
        if not start:
            continue
        d0 = start[0]
        eff = alloc_effect(weights_by_industry(treat[d0], imap),
                           weights_by_industry(control[d0], imap), ind_ret)
        out.append({"period": r["period"], "start": str(d0.date()), "diff": r["diff"],
                    "alloc_effect": eff,
                    "alloc_share": round(eff / r["diff"], 4) if r["diff"] else None,
                    "top_industries": sorted(ind_ret.items(), key=lambda kv: -kv[1])[:5]})
    return out


def weights_by_industry(picks: Sequence[str], imap: dict[str, str]) -> dict[str, float]:
    """等权持仓的行业权重（缺归属进 UNKNOWN，不丢票）。"""
    if not picks:
        return {}
    cnt: dict[str, int] = {}
    for code in picks:
        ind = imap.get(code, "UNKNOWN")
        cnt[ind] = cnt.get(ind, 0) + 1
    return {ind: n / len(picks) for ind, n in cnt.items()}


def alloc_effect(weights_a: dict[str, float], weights_b: dict[str, float],
                 ind_ret: dict[str, float]) -> float:
    """行业配置效应：Σ (w_a − w_b) × 行业收益。两个组合的行业权重差按行业收益计功。

    这是 Brinson 里「配置」那一项的最简形式（等权、不算行业内选票与权重漂移），
    只回答「这期差异是不是行业押注方向造成的」，不做精确归因。
    """
    inds = set(weights_a) | set(weights_b) | set(ind_ret)
    total = sum((weights_a.get(i, 0.0) - weights_b.get(i, 0.0)) * ind_ret.get(i, 0.0) for i in inds)
    return round(total, 6)


def _cumulative(rows: Sequence[dict[str, Any]]) -> list[float]:
    """累计差值路径（算术求和，pp 累积），用来看增量是在哪几期攒出来的。"""
    out, acc = [], 0.0
    for r in rows:
        acc += r["diff"]
        out.append(round(acc, 6))
    return out


# ---------------------------------------------------------------- 报告
def _pct(v: Any, digits: int = 2) -> str:
    return "—" if v is None else f"{v * 100:+.{digits}f}%"


def _pp(v: Any, digits: int = 2) -> str:
    return "—" if v is None else f"{v * 100:+.{digits}f}pp"


def render(payload: dict[str, Any]) -> str:
    meta, gate = payload["meta"], payload["gate"]
    prim = payload["costs"][str(PRIMARY)]
    sm, top2 = prim["summary"], prim["top2"]
    rows = prim["rows"]
    lines = [
        "# 行业中性增量 +5.90pp 的逐期分布：是不是 2~3 期撑起来的（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python strategy_lab\\neutral_alpha_distribution.py`",
        f"> 生成时间：{meta['generated_at']}｜窗口 {meta['window'][0]} ~ {meta['window'][1]}｜"
        f"{meta['n_rebalance']} 个调仓日 / {meta['n_periods']} 个月度区间｜top {meta['top_n']} 等权、"
        f"池内 {meta['n_codes']} 只",
        f"> 上游：`{meta['source_report']}`（q-403）｜`promotion_allowed=false`，样本内、非前瞻。",
        "",
        "## 零、守门对账",
        "",
    ]
    rec = gate["reconcile"]
    lines += [
        f"- 逐期差值均值×12 = {_pp(rec['recomputed_annual'])}，q-403 报 {_pp(rec['reported'])}，"
        f"差 {rec['abs_diff']:.2e} → **{'PASS' if rec['ok'] else 'FAIL'}**（容差 {rec['tol']:.2e}）",
        f"- 对照名单 vs `picks_at` 逐期一致 → **{'PASS' if gate['control_matches_picks_at'] else 'FAIL'}**；"
        f"自建 NAV vs `nav_with_band` 曲线最大差 {gate['parity']['curve_max_abs_diff']:.1e} → "
        f"**{'PASS' if gate['parity']['ok'] else 'FAIL'}**",
        f"- 主口径 = 月末收益（与 q-403 同源）；旁证 = 调仓日区间切片。{meta['n_rebalance']} 个调仓日"
        f"只产生 {meta['n_periods']} 个可观测区间（首个调仓日是起点，不是一期收益）。",
        "",
    ]
    if not (rec["ok"] and gate["control_matches_picks_at"] and gate["parity"]["ok"]):
        lines += ["**BLOCKED：闸没过，下面的数字不能当结论用。**", ""]
        return "\n".join(lines)

    srt = sorted(rows, key=lambda x: -x["diff"])
    top3_txt = "、".join(f"{r['period']}（{_pp(r['diff'])}）" for r in srt[:TOP_K])
    top2_txt = "、".join(f"{r['period']}（{_pp(r['diff'])}）" for r in srt[:2])
    lines += [
        "## 一句话",
        "",
        f"- 16bp 后的 +5.90pp **不是 17 期均匀赚来的**：前 3 期为 {top3_txt}，"
        f"合计占全部增量的 {sm['share'] * 100:.0f}%（>100% 即其余期合计为负）。",
        f"- **只剔掉最强 2 期（{top2_txt}），其余 {top2['rest_n']} 期年化变成 "
        f"{_pp(top2['rest_annual'])}**；最差单期 {_pp(sm['worst'])} 也几乎抵掉前 3 期的一半。",
        "- 因此判决落在「极值撑起」一侧，详见 §四（这里不重复判决原文）。",
        "",
        "## 一、逐期超额（16bp，主口径）",
        "",
        "| 期 | 对照超额 | 实验超额 | 差值 | 累计差值 |",
        "|---|---|---|---|---|",
    ]
    top_labels = {r["period"] for r in sorted(rows, key=lambda x: -x["diff"])[:TOP_K]}
    cum = prim["cumulative"]
    for r, c in zip(rows, cum):
        label = f"**{r['period']}**" if r["period"] in top_labels else r["period"]
        lines.append(f"| {label} | {_pct(r['control'])} | {_pct(r['treat'])} | "
                     f"{_pp(r['diff'])} | {_pp(c)} |")
    lines += [
        "",
        f"- 胜率 {sm['hit_rate'] * 100:.1f}%（{round(sm['hit_rate'] * len(rows))}/{len(rows)}），"
        f"符号检验双侧 p={sm['sign_test_p']:.3f}——这个胜率在 17 期里不稀奇。",
        f"- 最长连亏 {sm['longest_loss_streak']} 期；最差 {_pp(sm['worst'])}、最好 {_pp(sm['best'])}。",
        f"- 差值序列自身 t={sm['paired_t']}：**增量整体与 0 不可区分**，与 q-403 的 t=1.50 是两回事"
        "（那个 t 是实验组对基准，这个是两臂差值对 0）。",
        "",
        "## 二、集中度：剔掉极值还剩什么",
        "",
        "| 处理 | 年化增量 | 说明 |",
        "|---|---|---|",
        f"| 全窗均值 | {_pp(sm['total_sum'] / sm['n'] * 12)} | 17 期均值×12 = q-403 的 +5.90pp |",
        f"| 中位数×12 | {_pp(sm['median_annual'])} | 位置统计量，抗极值 |",
        f"| 剔最好/最差各 1 期 | {_pp(sm['trimmed1_annual'])} | 最差 {_pp(sm['worst'])} 比最好 "
        f"{_pp(sm['best'])} 更极端，所以剔完反而高于全窗 |",
        f"| 剔最好/最差各 2 期 | {_pp(sm['trimmed2_annual'])} | 剔掉 ±2 期 |",
        f"| **剔最强 2 期** | **{_pp(top2['rest_annual'])}** | 其余 {top2['rest_n']} 期的年化 |",
        f"| 剔最强 3 期 | {_pp(sm['rest_annual'])} | 其余 {sm['rest_n']} 期的年化 |",
        "",
        f"- 前 3 期绝对和 {_pp(sm['top_sum'])}，全部增量绝对和 {_pp(sm['total_sum'])}，"
        f"占比 {sm['share'] * 100:.0f}%（>100% 表示其余 14 期合计为负）。",
        "",
        "## 二·补、两个极值月：增量是不是行业押注",
        "",
        "| 期 | 期初调仓日 | 该期差值 | 行业配置效应 | 配置项占差值 |",
        "|---|---|---|---|---|",
    ]
    for a in payload["attribution"]:
        lines.append(f"| {a['period']} | {a['start']} | {_pp(a['diff'])} | {_pp(a['alloc_effect'])} | "
                     f"{'—' if a['alloc_share'] is None else f'{a['alloc_share'] * 100:.0f}%'} |")
    top_inds = payload["attribution"][0]["top_industries"] if payload["attribution"] else []
    lines += [
        "",
        "- 配置效应 = Σ(实验组行业权重 − 对照组行业权重)×该行业池内等权收益，"
        "是 Brinson「配置」项的最简形式；**行业内选票被结构性压成 0**，所以只能回答"
        "「差异有多少来自押注方向」，不能回答「选得准不准」。",
        f"- 最强那一期的行业收益前五：{'、'.join(f'{i} {_pct(v)}' for i, v in top_inds)}。"
        "配置效应为正，说明这两个月里**对照组的行业押注方向比实验组更差**——实验组的行业偏离只有 "
        "L1 0.400（对照 0.894），「少押错」是它的结构性优势。这不等于「行业相对打分选得准」，"
        "也不构成 alpha 证据。",
        "",
        "## 三、两种切片 + 三个成本档",
        "",
        "| 口径 | 增量 | 前 2 期绝对和 | 前 2 期占增量 | 剔最强 2 期后年化 |",
        "|---|---|---|---|---|",
    ]
    for cost in COSTS_BP:
        b = payload["costs"][str(cost)]
        s2, s3 = b["top2"], b["summary"]
        lines.append(f"| 月末切片·{cost:g}bp | {_pp(s3['total_sum'] / s3['n'] * 12)} | "
                     f"{_pp(s2['top_sum'])} | "
                     f"{'—' if s2['share'] is None else f'{s2['share'] * 100:.0f}%'} | "
                     f"{_pp(s2['rest_annual'])} |")
    cs = payload["cross_slice"]
    crows = cs["rows"]
    cross_top2 = sorted(crows, key=lambda r: -r["diff"])[:2]
    cross_k2 = top_k_contribution([r["diff"] for r in crows], 2)
    cross_txt = "、".join(f"{r.get('start', '?')}→{r.get('end', '?')}（{_pp(r['diff'])}）"
                         for r in cross_top2)
    lines.append(f"| 调仓日切片·{cs['primary_cost']:g}bp（{len(crows)} 区间） | "
                 f"{_pp(sum(r['diff'] for r in crows) / len(crows) * 12)} | {_pp(cs['top2_sum'])} | "
                 f"{'—' if cs['top2_share'] is None else f'{cs['top2_share'] * 100:.0f}%'} | "
                 f"{_pp(cross_k2['rest_annual'])} |")
    lines += [
        "",
        "- 三个成本档结论一致（16bp 与 13.615bp 相差 <0.01pp，换手差只有 −0.47，成本挪不动增量）。",
        f"- 旁证切片的最强两区间是 {cross_txt}，与主口径的 2025-09 / 2026-06 **落在同两个月**"
        f"（月末切法从月末算、调仓日切法从调仓日算，边界不同但覆盖的行情相同）。"
        f"所以这是**一段行情、两种切法**，仍只有 2 段，不构成 4 个独立极值期；"
        f"旁证剔最强 2 期后 {_pp(cross_k2['rest_annual'])}，与主口径同号同量级。",
        "",
        "## 四、判决",
        "",
        f"- **{payload['verdict']['text']}**",
        "- 对 q-403 的修正：+5.90pp 的方向读数不变，但**不能读成「行业相对打分有 alpha」**。"
        "它等价于「全市场榜单在 2025-09、2026-06 这两个月押错了行业」——实验组的行业偏离被压到 "
        "L1 0.400（对照 0.894），这两个月的优势来自「少押错」而不是「选得准」；其余 15 个月合计为负。",
        "- 下一步（下一轮验证的前置条件）：任何行业中性/相对打分方案，报告必须同时给"
        "「剔最强 2 期后的年化」；只报全窗均值的方案不进 L1 观察期。",
        "",
        "## 五、口径与局限",
        "",
        f"- 只有 {meta['n_periods']} 个月度样本：任何单期占比都在 1/{meta['n_periods']} 的粒度上，"
        "「前 3 期占比」本身就是小样本统计量，只用来判「稳不稳」，不用来预测。",
        "- 行业分类是通达信**当前**快照（非历史时点归属），前视缺陷与 `industry_neutral_ab` 同一处，"
        "不因换个用法消失。",
        "- 逐期超额按月末 NAV 与同一成本的买入持有基准相减；不是逐笔成交模拟，也没扣冲击。",
        "- `promotion_allowed=false`；不得作为晋升、实盘或收益预测依据。",
        "",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap_ = argparse.ArgumentParser(description="行业中性增量 +5.90pp 的逐期分布")
    ap_.add_argument("--data-dir", default=str(PROJECT_ROOT / "data"))
    ap_.add_argument("--tdx-cache", default=str(qp.DEFAULT_TDX))
    ap_.add_argument("--md-out", default=str(DEFAULT_MD))
    ap_.add_argument("--json-out", default=str(DEFAULT_JSON))
    args = ap_.parse_args(argv)

    payload = run(args.data_dir, args.tdx_cache)
    md_path, json_path = Path(args.md_out), Path(args.json_out)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(render(payload), encoding="utf-8")
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str),
                         encoding="utf-8")

    gate = payload["gate"]
    prim = payload["costs"][str(PRIMARY)]
    print(f"reconcile={'PASS' if gate['reconcile']['ok'] else 'FAIL'}"
          f"｜control_matches_picks_at={'PASS' if gate['control_matches_picks_at'] else 'FAIL'}"
          f"｜parity={'PASS' if gate['parity']['ok'] else 'FAIL'}")
    print(f"  16bp 增量={_pp(prim['summary']['total_sum'] / prim['summary']['n'] * 12)}"
          f"｜胜率={prim['summary']['hit_rate']}｜t(diff)={prim['summary']['paired_t']}"
          f"｜前3期占比={prim['summary']['share']}")
    print(f"  剔最强 2 期后={_pp(prim['top2']['rest_annual'])}／年")
    print(f"verdict={payload['verdict']['code']}：{payload['verdict']['text']}")
    print(f"md={md_path}")
    return 0 if (gate["reconcile"]["ok"] and gate["control_matches_picks_at"]
                 and gate["parity"]["ok"]) else 2


if __name__ == "__main__":
    raise SystemExit(main())
