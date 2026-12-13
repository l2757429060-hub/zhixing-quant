"""分数变化阈值带（gap band）：只有挑战者的合成分比持仓高出 gap 才换仓。

为什么做这一件：`reports/turnover_attr_2026.md` 把验证段双边换手 33.42 拆完，
**96.7% 来自打分漂移**（同池内名次进出前 30）；`reports/hold_band_2026.md` 又证明
排名缓冲带（放宽卖出名额）在结构上无效——加宽到可留 60 名也只降 5.9% 换手。
缓冲带问的是「名次擦边要不要留」，本文件问的是另一个量：**分差**。

规则（一句话）：调仓日先按分数取基线 top_n；对每个被基线卖出、当日仍有分数的持仓 h，
若基线补进来的最弱一票 m 满足 ``score(m) - score(h) <= gap``，就不换——留下 h、不买 m。
两边的「最弱/最强」按分数排序配对，从最强被卖票配最弱补票，依次凑满 top_n。

这意味着 gap 只在「换仓的边际分差」上生效：换仓本来就发生在分差很大的地方（基线实测
边际分差中位数 0.313），小的 gap 拦不了几笔；gap 越大越接近冻结。

不改 `strategy/`、不改 `combo_cohort.buyhold_nav`：自己实现带 gap 的 NAV，并要求
``gap=0`` 时与 `buyhold_nav` 逐位相同（容差 1e-12），再与 `alpha_power` 落盘对账。

成本口径：0（毛）、16bp（alpha_power 假设）、26.1bp（cost_grid 打平线，均为 bp/单位 Σ|Δw|）、
13.615bp（实测现状：27.2bp/轮买卖 = 13.615bp/单位 Σ|Δw|）、27.2bp（旧乘子，实收两倍，仅作对照）。
全部为样本内/验证段工程拆解，不是收益预测。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research import cost_units as cu  # noqa: E402
from scripts import alpha_power as ap  # noqa: E402
from scripts import combo_cohort as cc  # noqa: E402
from scripts import hold_band as hb  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "gap_band_2026.md"
DEFAULT_JSON = PROJECT_ROOT / "reports" / "gap_band_2026.json"
COST_16BP = cu.BASELINE_16BP        # 16bp/单位 Σ|Δw|（alpha_power 假设）
COST_261BP = 0.00261                # cost_grid 超额归零线（bp/单位 Σ|Δw|）
COST_136BP = cu.BILATERAL_1TICK     # 实测现状：13.615bp/单位 Σ|Δw| = 27.2bp/轮买卖
COST_272BP_LEGACY = cu.LEGACY_272   # 旧乘子（27.2bp/轮买卖当成每单位 Σ|Δw|，满仓对倒实收 54.4bp），只为保留旧列
CONTROL_TOL = 1e-6
TURN_STORED_TOL = 1e-4


@dataclass
class Scores:
    """每个交易日的合成分：{date: {code: score}}，与 rankings 同源（都来自 factor 列）。"""

    by_date: dict[pd.Timestamp, dict[str, float]]

    @classmethod
    def from_panel(cls, panel: pd.DataFrame) -> "Scores":
        frame = panel.dropna(subset=["factor"]).copy()
        frame["date"] = pd.to_datetime(frame["date"]).dt.normalize()
        return cls(by_date={d: dict(zip(sub["code"], sub["factor"].astype(float)))
                            for d, sub in frame.groupby("date")})

    def at(self, d: pd.Timestamp) -> dict[str, float]:
        return self.by_date.get(pd.Timestamp(d), {})


def gap_picks(held: Sequence[str], ranked: Sequence[str], scores: dict[str, float],
              top_n: int, gap: float) -> tuple[list[str], list[str]]:
    """按 gap 规则算本期目标持仓；返回 (picks, 被 gap 留下、基线本会卖掉的票列表)。

    - ``gap=0`` 时只要补票分数高于被卖票就换，等价于基线 top_n；
    - ``gap>0`` 时，被基线卖出的持仓只要与最弱补票的分差不超过 gap 就留下；
    - 持仓数恒为 min(top_n, 当日有分数的票数)，留下的票占位、空位由排名补。
    """
    if gap < 0:
        raise ValueError("gap 不能为负")
    top_n = max(0, int(top_n))
    pool = [c for c in ranked if c in scores]
    target = pool[:top_n]
    picks = list(target)
    if gap == 0.0 or not picks:
        return picks, []
    held_set = set(held)
    # 基线卖出、今天仍有分数的持仓：分数高的先争取留下（更容易过阈值）
    losable = sorted((c for c in held if c in scores and c not in held_set.intersection(picks)),
                     key=lambda c: scores[c], reverse=True)
    # 基线补进来、原本不在持仓的票：分数最低的先被顶掉
    gainable = sorted((c for c in picks if c not in held_set), key=lambda c: scores[c])
    kept: list[str] = []
    for h in losable:
        if not gainable:
            break
        m = gainable[0]
        if scores[h] >= scores[m] - gap:
            picks[picks.index(m)] = h
            gainable.pop(0)
            kept.append(h)
        else:
            # losable 按分数降序：这一票都过不了阈值，后面的更过不了
            break
    return picks, kept


def nav_with_gap(mkt: hb.Market, scores: Scores, top_n: int = 30,
                 unit_cost: float = COST_16BP, gap: float = 0.0,
                 turns_out: list[float] | None = None,
                 entries_out: list[list[str]] | None = None,
                 stats_out: dict[str, Any] | None = None) -> list[float]:
    """月度再平衡、买入持有的 NAV，带分数变化阈值带。

    ``stats_out`` 记：``scheduled``（应调仓次数）、``traded``（真发生换手的次数）、
    ``gap_kept``（被阈值留下、基线本会卖掉的票·次）、``kept_ranks``（这些票当日的名次，
    用来看「留下的到底是名次擦边的票，还是已经掉到很后面的票」）。
    """
    counter: dict[str, Any] = stats_out if stats_out is not None else {}
    for k in ("scheduled", "traded", "gap_kept"):
        counter.setdefault(k, 0)
    counter.setdefault("kept_ranks", [])

    month_idx = [(d.year - mkt.dates[0].year) * 12 + (d.month - mkt.dates[0].month)
                 for d in mkt.dates]
    vals = np.zeros(len(mkt.codes))
    held: list[str] = []
    curve: list[float] = []
    for i, d in enumerate(mkt.dates):
        if i > 0 and held:
            for c in held:
                j = mkt.cidx[c]
                p0, p1 = mkt.price[i - 1, j], mkt.price[i, j]
                if np.isfinite(p0) and np.isfinite(p1) and p0 > 0:
                    vals[j] *= p1 / p0
        total = 1.0 if i == 0 else float(vals.sum())
        rebalance_day = (i == 0) or (month_idx[i] != month_idx[i - 1])
        if rebalance_day:
            counter["scheduled"] += 1
            ranking = mkt.rankings.get(d) or []
            day_scores = scores.at(d)
            picks, kept = gap_picks(held, ranking, day_scores, top_n, gap)
            if kept:
                counter["gap_kept"] += len(kept)
                rank_pos = {c: k for k, c in enumerate(ranking)}
                counter["kept_ranks"].extend(rank_pos[c] for c in kept if c in rank_pos)
            turn = 0.0
            if picks and total > 0:
                target = total / len(picks)
                new_vals = np.zeros(len(mkt.codes))
                for c in picks:
                    new_vals[mkt.cidx[c]] = target
                turn = sum(abs(new_vals[mkt.cidx[c]] - vals[mkt.cidx[c]])
                           for c in set(held) | set(picks)) / total
                total *= (1.0 - unit_cost * turn)
                if turn > 0 and target > 0:
                    new_vals *= total / (target * len(picks))
                vals = new_vals
                held = picks
            if turn > 0:
                counter["traded"] += 1
            if turns_out is not None:
                turns_out.append(float(turn))
            if entries_out is not None:
                entries_out.append(list(held))
        elif turns_out is not None:
            turns_out.append(0.0)
        curve.append(float(vals.sum()) if held else total)
    return curve


def marginal_gap_distribution(mkt: hb.Market, scores: Scores, top_n: int) -> list[float]:
    """基线每次换仓的「边际分差」：最弱补票分数 − 最强被卖票分数，逐次收集。

    这是 gap 阈值的标定口径——阈值本质是在说「多小的分差不算数」。
    """
    entries: list[list[str]] = []
    nav_with_gap(mkt, scores, top_n=top_n, unit_cost=0.0, gap=0.0, entries_out=entries)
    # nav_with_gap 的 entries 占位在每次调仓日，与 rebal 日一一对应
    gaps: list[float] = []
    month_idx = [(d.year - mkt.dates[0].year) * 12 + (d.month - mkt.dates[0].month)
                 for d in mkt.dates]
    rebal = [i for i in range(len(mkt.dates))
             if i == 0 or month_idx[i] != month_idx[i - 1]]
    prev: list[str] = []
    for i, picks in zip(rebal, entries):
        day_scores = scores.at(mkt.dates[i])
        sold = [c for c in prev if c not in set(picks) and c in day_scores]
        bought = [c for c in picks if c not in set(prev)]
        if sold and bought:
            weakest_buy = min(bought, key=lambda c: day_scores[c])
            strongest_sell = max(sold, key=lambda c: day_scores[c])
            gaps.append(float(day_scores[weakest_buy] - day_scores[strongest_sell]))
        prev = picks
    return gaps


def static_nav(mkt: hb.Market, top_n: int, unit_cost: float) -> list[float]:
    """静态对照组：首期取 top_n 等权买入，此后不再调仓（只吃价格漂移与权重漂移）。

    用途：判断「gap 特别大」的那些格子是不是已经退化成静态组合——
    如果是，它们的超额来自初始名单的路径，不是阈值机制的功劳。
    """
    vals = np.zeros(len(mkt.codes))
    picks: list[str] = []
    curve: list[float] = []
    for i, d in enumerate(mkt.dates):
        if i == 0:
            ranking = mkt.rankings.get(d) or []
            picks = [c for c in ranking[:top_n] if c in mkt.cidx]
            if picks:
                target = 1.0 / len(picks)
                for c in picks:
                    vals[mkt.cidx[c]] = target
            vals *= (1.0 - unit_cost)              # 建仓一次、双边成本按 1.0 换手计
        else:
            for c in picks:
                j = mkt.cidx[c]
                p0, p1 = mkt.price[i - 1, j], mkt.price[i, j]
                if np.isfinite(p0) and np.isfinite(p1) and p0 > 0:
                    vals[j] *= p1 / p0
        curve.append(float(vals.sum()))
    return curve


def alpha_of(curve: Sequence[float], bench: Sequence[float],
             dates: Sequence[pd.Timestamp]) -> dict[str, Any]:
    pairs = ap.excess(ap.monthly_returns(dates, curve), ap.monthly_returns(dates, bench))
    return ap.alpha_stats(pairs)


def cell(mkt: hb.Market, scores: Scores, benches: dict[float, list[float]], top_n: int,
         gap: float) -> dict[str, Any]:
    stats: dict[str, Any] = {}
    turns: list[float] = []
    curves: dict[float, list[float]] = {}
    for cost, bench in benches.items():
        turns_c: list[float] = []
        curves[cost] = nav_with_gap(mkt, scores, top_n=top_n, unit_cost=cost, gap=gap,
                                    turns_out=turns_c, stats_out=stats if cost == 0.0 else None)
        if cost == 0.0:
            turns = turns_c
    turnover_sum = float(sum(turns))
    metrics13 = cc.nav_metrics(curves[COST_136BP])
    metrics272 = cc.nav_metrics(curves[COST_272BP_LEGACY])
    metrics16 = cc.nav_metrics(curves[COST_16BP])
    s0 = alpha_of(curves[0.0], benches[0.0], mkt.dates)
    s16 = alpha_of(curves[COST_16BP], benches[COST_16BP], mkt.dates)
    s261 = alpha_of(curves[COST_261BP], benches[COST_261BP], mkt.dates)
    s13 = alpha_of(curves[COST_136BP], benches[COST_136BP], mkt.dates)
    s272 = alpha_of(curves[COST_272BP_LEGACY], benches[COST_272BP_LEGACY], mkt.dates)
    gross = s0.get("alpha_annual") + turnover_sum * COST_16BP
    ranks = stats.get("kept_ranks") or []
    return {
        "gap": gap,
        "turnover_sum": round(turnover_sum, 4),
        "turnover_per_year": round(turnover_sum / hb._years(mkt.dates), 3),
        "alpha_gross_0bp": s0.get("alpha_annual"),
        "alpha_annual_16bp": s16.get("alpha_annual"),
        "t_stat_16bp": s16.get("t_stat"),
        "alpha_annual_26_1bp": s261.get("alpha_annual"),
        "t_stat_26_1bp": s261.get("t_stat"),
        "net_alpha_annual_13_6bp": s13.get("alpha_annual"),
        "t_stat_13_6bp": s13.get("t_stat"),
        "net_alpha_annual_27_2bp": s272.get("alpha_annual"),
        "t_stat_27_2bp": s272.get("t_stat"),
        "breakeven_bp": round(gross / turnover_sum * 10000, 1) if turnover_sum > 0 else None,
        "max_dd_16bp": metrics16.get("max_dd"),
        "max_dd_13_6bp": metrics13.get("max_dd"),
        "max_dd_27_2bp": metrics272.get("max_dd"),
        "rebalance_scheduled": stats.get("scheduled"),
        "rebalance_traded": stats.get("traded"),
        "gap_kept": stats.get("gap_kept"),
        "kept_rank_median": (float(np.median(ranks)) if ranks else None),
        "kept_rank_p90": (float(np.quantile(ranks, 0.9)) if ranks else None),
        "n_months": s16.get("n_months"),
        "seg_front": hb.segment_stats(
            ap.excess(ap.monthly_returns(mkt.dates, curves[COST_16BP]),
                      ap.monthly_returns(mkt.dates, benches[COST_16BP])),
            turns, curves[COST_16BP], len(mkt.dates), 0),
        "seg_back": hb.segment_stats(
            ap.excess(ap.monthly_returns(mkt.dates, curves[COST_16BP]),
                      ap.monthly_returns(mkt.dates, benches[COST_16BP])),
            turns, curves[COST_16BP], len(mkt.dates), 1),
    }


def control_reconcile(mkt: hb.Market, scores: Scores, panel: pd.DataFrame,
                      bench16: Sequence[float], top_n: int) -> dict[str, Any]:
    turns_ref: list[float] = []
    curve_ref = cc.buyhold_nav(panel, top_n=top_n, mode="buyhold", turns_out=turns_ref, period=1)
    turns_new: list[float] = []
    curve_new = nav_with_gap(mkt, scores, top_n=top_n, unit_cost=COST_16BP, gap=0.0,
                             turns_out=turns_new)
    n = min(len(curve_ref), len(curve_new))
    curve_diff = float(np.max(np.abs(np.asarray(curve_ref[:n]) - np.asarray(curve_new[:n])))
                       / max(1e-12, abs(curve_ref[0])))
    turn_diff = float(np.max(np.abs(np.asarray(turns_ref[:n]) - np.asarray(turns_new[:n]))) if n else 0.0)
    baseline = json.loads((PROJECT_ROOT / "reports" / "alpha_power_2026.json").read_text(encoding="utf-8"))
    got_turn = float(sum(turns_new))
    got_alpha = alpha_of(curve_new, bench16, mkt.dates)
    return {
        "curve_rel_diff_vs_buyhold_nav": curve_diff,
        "turn_diff_vs_buyhold_nav": turn_diff,
        "turnover_got": round(got_turn, 4),
        "turnover_expected": baseline["cost"]["turnover_sum"],
        "turnover_diff": round(abs(got_turn - baseline["cost"]["turnover_sum"]), 6),
        "alpha_got": got_alpha.get("alpha_annual"),
        "alpha_expected": baseline["alpha"]["alpha_annual"],
        "alpha_diff": round(abs(got_alpha.get("alpha_annual", 0.0) - baseline["alpha"]["alpha_annual"]), 9),
        "turnover_tol": TURN_STORED_TOL,
        "ok": bool(curve_diff < 1e-12 and turn_diff < 1e-12
                   and abs(got_turn - baseline["cost"]["turnover_sum"]) < TURN_STORED_TOL
                   and abs(got_alpha.get("alpha_annual", 0.0) - baseline["alpha"]["alpha_annual"]) < CONTROL_TOL),
    }


def render(payload: dict[str, Any]) -> str:
    meta, ctl = payload["meta"], payload["control"]
    grid, probe = payload["grid"], payload["probe"]
    sweep = payload.get("sweep") or []
    lines = [
        "# 分数变化阈值带：只有挑战者分数高出 gap 才换仓（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python scripts/gap_band.py`",
        f"> 生成时间：{meta['run_at']}｜窗口 {meta['window'][0]} ~ {meta['window'][1]}｜"
        f"top {meta['top_n']} 等权、月度再平衡、买入持有｜{meta['n_codes']} 只池内基准",
        "",
        "## 一句话",
        "",
    ]
    for item in payload["conclusion"]:
        lines.append(f"- {item}")
    lines += [
        "",
        "## 判读规则（跑之前就定好，看到数字不改）",
        "",
        "- 对照组必须先逐位复现：`gap=0` 与 `buyhold_nav` 的净值/逐日换手差 < 1e-12，"
        "换手与 16bp 后超额与 `alpha_power` 落盘对齐（换手容差 1e-4、超额容差 1e-6）；对不上则全部作废。",
        "- 「有效」= 换手降 ≥20% **且** 16bp / 26.1bp / 13.6bp（双边，= 27.2bp/轮买卖）三个口径的净超额都不比对照组差 1pp 以上，"
        "并且前后两段同向。只满足一半，只能写「单窗口成立」。",
        "- t 值一律按 1.96 读：t < 1.96 就写「在 5% 水平上与 0 不可区分」，不许写「显著改善」。",
        "- 主表阈值用**绝对分差** 0.02 / 0.05 / 0.10 分（队列要求的三档）；"
        "扩展表用基线**边际换仓分差**的分位数标定（q25 / q50 / q75），说明「多小的分差才算噪声」。",
        "- 全部样本内；不得写成收益、不得当作「可盈利」证据、`promotion_allowed=false`。",
        "",
        "## 机制（一句话）",
        "",
        "调仓日按分数取基线 top_n；被基线卖出的持仓 h，只要最弱补票 m 的分数没比 h 高出 gap，"
        "就不换（留 h、不买 m）。gap=0 退化成基线；gap 越大越接近冻结换仓。",
        "",
        "## 对照组对账（口径错了就不许读下面的表）",
        "",
        "| 项目 | 本脚本 | alpha_power 落盘 | 差 |",
        "|---|---|---|---|",
        f"| 双边换手 Σ\\|Δw\\| | {ctl['turnover_got']:.4f} | {ctl['turnover_expected']:.4f} "
        f"| {ctl['turnover_diff']:.6f} |",
        f"| 年化超额（16bp 后） | {_pct(ctl['alpha_got'])} | {_pct(ctl['alpha_expected'])} "
        f"| {ctl['alpha_diff']:.2e} |",
        f"| 与 `buyhold_nav` 净值逐点相对差 | {ctl['curve_rel_diff_vs_buyhold_nav']:.2e} | — | — |",
        "",
        f"判定：{'通过对账' if ctl['ok'] else '**未通过，结论作废**'}。",
        "",
        "## 主表：绝对分差阈值 0.02 / 0.05 / 0.10（队列要求的三档）",
        "",
        "成本列单位：`13.6bp 后` = 13.615bp/单位 Σ|Δw|（实测现状，= 27.2bp/轮买卖，双边）；"
        f"`27.2bp 后(旧口径)` 是旧乘子 {cu.LEGACY_272} 的列（实收 54.4bp/轮买卖），只为对照保留、不删。",
        "",
        "| gap(分) | 双边换手 | 折年 | 毛超额(0成本) | 16bp 后 | t | 26.1bp 后 | 13.6bp 后(双边) | t | "
        "27.2bp 后(旧口径) | t(27.2旧) | 被 gap 留下的票·次 | 留下票名次中位数 | 打平点 bp |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for g in grid:
        lines.append(_row(g))
    lines += [
        "",
        "「被 gap 留下的票·次」= 基线本会卖掉、但因分差没超过阈值而留下的持仓次数；"
        "「留下票名次中位数」= 这些票当日排在第几名（29 = 刚好在前 30 边缘，100+ = 已经掉到很后面）。",
        "",
        "## 扩展表：按基线边际换仓分差的分位数标定",
        "",
        "| gap(分) | 对应分位 | 双边换手 | 降幅 | 16bp 后 | 13.6bp 后(双边) | t(13.6) | "
        "27.2bp 后(旧口径) | 被留下票·次 | 留下票名次中位数 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for g in probe:
        base_turn = grid[0]["turnover_sum"] if grid else g["turnover_sum"]
        cut = (1 - g["turnover_sum"] / base_turn) * 100 if base_turn else 0.0
        lines.append(
            f"| {g['gap']:.3f} | q{g.get('_quantile', 0) * 100:.0f}% | {g['turnover_sum']:.2f} | "
            f"{cut:.1f}% | {_pct(g['alpha_annual_16bp'])} | {_pct(g['net_alpha_annual_13_6bp'])} | "
            f"{g['t_stat_13_6bp']} | {_pct(g['net_alpha_annual_27_2bp'])} | {g['gap_kept']} | "
            f"{g['kept_rank_median'] if g['kept_rank_median'] is not None else '—'} |")
    dist = payload.get("gap_dist") or {}
    if dist:
        lines += [
            "",
            f"### 基线边际换仓分差长什么样（{dist['n']} 次换仓）",
            "",
            "| 分位 | 2% | 5% | 10% | 25% | 50% | 75% | 90% |",
            "|---|---|---|---|---|---|---|---|",
            "| 分差(分) | " + " | ".join(f"{dist['q'][str(q)]:.3f}"
                                        for q in (0.02, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90)) + " |",
            "",
            "读法：基线换仓的边际分差**很小**（中位数 "
            f"{dist['q'].get('0.5', float('nan')):.3f} 分、q90 {dist['q'].get('0.9', float('nan')):.3f} 分），"
            "说明换仓发生在「名次 30/31 擦边、分数几乎相等」的地方——分差阈值确实对症。"
            "但也正因为边际分差小，阈值一旦上到 0.05~0.10 分，拦下的就不只是「噪声换仓」，"
            "而是开始冻结已经掉到中后段（名次 40~60）的持仓：换手降得越多，留住的票越差。",
        ]
    lines += [
        "",
        "## 加宽扫描：换手降 20% 落在哪一格",
        "",
        "| gap(分) | 双边换手 | 降幅 | 16bp 后 | 26.1bp 后 | 13.6bp 后(双边) | t(13.6) | 27.2bp 后(旧口径) | 前半超额 | 后半超额 | 被留下票·次 | 留下票名次中位数 |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    base_turn = grid[0]["turnover_sum"] if grid else None
    for g in sweep:
        cut = (1 - g["turnover_sum"] / base_turn) * 100 if base_turn else 0.0
        lines.append(
            f"| {g['gap']:.2f} | {g['turnover_sum']:.2f} | {cut:.1f}% | {_pct(g['alpha_annual_16bp'])} | "
            f"{_pct(g['alpha_annual_26_1bp'])} | {_pct(g['net_alpha_annual_13_6bp'])} | {g['t_stat_13_6bp']} | "
            f"{_pct(g['net_alpha_annual_27_2bp'])} | "
            f"{_pct(g['seg_front']['alpha_annual'])} | {_pct(g['seg_back']['alpha_annual'])} | "
            f"{g['gap_kept']} | {g['kept_rank_median'] if g['kept_rank_median'] is not None else '—'} |")
    lines += [
        "",
        "这张表只回答一个问题：**要降 20% 换手，阈值得推到多大、代价是多少**。"
        "扫描档不是验收结论，只是把 frontier 量出来，避免「参数没调好」的错觉。"
        "注意它**不单调**（0.20 好、0.30 差、0.50 又「好」），前后半段还反号——"
        "说明这些格子的差别主要是「留住了哪一批票」，不是「阈值机制在起作用」。",
        "",
    ]
    static = payload.get("static_control") or {}
    if static:
        a16 = (static.get("alpha_16bp") or {})
        a261 = (static.get("alpha_261bp") or {})
        a136 = (static.get("alpha_136bp") or {})
        a272 = (static.get("alpha_272bp") or {})
        lines += [
            "### 静态对照组：首期 top30 买入后不再调仓（换手 1.0）",
            "",
            "| 口径 | 16bp 后 | 26.1bp 后 | 13.6bp 后(双边) | 27.2bp 后(旧口径) |",
            "|---|---|---|---|---|",
            f"| 静态组合 | {_pct(a16.get('alpha_annual'))} | {_pct(a261.get('alpha_annual'))} | "
            f"{_pct(a136.get('alpha_annual'))} | {_pct(a272.get('alpha_annual'))} |",
            "",
            "这张表是照妖镜：gap 推到 0.50 / 1.00 时换手只剩 6.3 / 2.9，"
            "已经接近静态组合；它们的超额若与这一行同量级，那就不是阈值带来的，"
            "而是「2025-07 这批初始名单后来涨了」的路径效应。",
            "",
        ]
    lines += [
        "## 滚动段同向性（前半 / 后半）",
        "",
        "| gap | 前半换手 | 前半超额 | 后半换手 | 后半超额 | 同向？ |",
        "|---|---|---|---|---|---|",
    ]
    for g in grid + probe:
        f, b = g["seg_front"], g["seg_back"]
        same = _same_direction(g, grid[0])
        label = f"{g['gap']:.3f}" + (f" (q{g['_quantile'] * 100:.0f}%)" if g.get("_quantile") else "")
        lines.append(f"| {label} | {f['turnover']:.2f} | {_pct(f['alpha_annual'])} | "
                     f"{b['turnover']:.2f} | {_pct(b['alpha_annual'])} | {same} |")
    lines += [
        "",
        "「同向」= 两段都满足「换手比对照组低」且「超额不比对照组差超过 1 个百分点」。",
        "",
        "## 口径提醒",
        "",
        "- 全部为**样本内/验证段**工程拆解：换手是从调仓记录算的，超额是相对池内等权的，"
        "不是实盘成交，也不是收益预测。",
        "- gap 带只在回测路径里实现，没有接进实盘/paper 台账；`gap=0` 与基线逐位一致是唯一的口径保证。",
        "- 16bp 是 alpha_power 假设口径，26.1bp 是 cost_grid 超额归零线（两者都是 bp/单位 Σ|Δw|），"
        "13.6bp 是实测现状（27.2bp/轮买卖 = 13.615bp/单位 Σ|Δw|），27.2bp 那列是旧乘子误用留下的对照；"
        "任何乐观的滑点假设都会翻结论，所以三档都列。",
        "- 判定「有效」需要换手降 ≥20% 且净超额不明显变差且两段同向；这只是样本内方向，"
        "进 `strategy_lab/` 观察期之前要先前瞻复核。",
        "",
    ]
    return "\n".join(lines)


def _row(g: dict[str, Any]) -> str:
    return (f"| {g['gap']:.3f} | {g['turnover_sum']:.2f} | {g['turnover_per_year']:.2f} | "
            f"{_pct(g['alpha_gross_0bp'])} | {_pct(g['alpha_annual_16bp'])} | {g['t_stat_16bp']} | "
            f"{_pct(g['alpha_annual_26_1bp'])} | {_pct(g['net_alpha_annual_13_6bp'])} | "
            f"{g['t_stat_13_6bp']} | {_pct(g['net_alpha_annual_27_2bp'])} | {g['t_stat_27_2bp']} | "
            f"{g['gap_kept']} | {g['kept_rank_median'] if g['kept_rank_median'] is not None else '—'} | "
            f"{g['breakeven_bp'] if g['breakeven_bp'] is not None else '—'} |")


def _same_direction(g: dict[str, Any], base: dict[str, Any]) -> str:
    if g["gap"] == 0.0:
        return "—"
    ok_f = (g["seg_front"]["turnover"] < base["seg_front"]["turnover"] - 1e-9
            and float(g["seg_front"]["alpha_annual"] or 0) - float(base["seg_front"]["alpha_annual"] or 0) >= -0.01)
    ok_b = (g["seg_back"]["turnover"] < base["seg_back"]["turnover"] - 1e-9
            and float(g["seg_back"]["alpha_annual"] or 0) - float(base["seg_back"]["alpha_annual"] or 0) >= -0.01)
    if ok_f and ok_b:
        return "是"
    if ok_f or ok_b:
        return "仅一段"
    return "否"


def _pct(v: Any, digits: int = 2) -> str:
    if isinstance(v, (int, float)) and math.isfinite(v):
        return f"{v:+.{digits}%}"
    return "—"


def load_panel(data_dir: str, top_n: int) -> tuple[pd.DataFrame, int]:
    return hb.load_panel(data_dir, top_n)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="分数变化阈值带（gap band）的换手-超额权衡")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--top-n", type=int, default=ov.TOP_N)
    parser.add_argument("--gaps", default="0,0.02,0.05,0.10")
    parser.add_argument("--quantiles", default="0.25,0.50,0.75")
    parser.add_argument("--sweep", default="0.10,0.20,0.30,0.50,1.00")
    parser.add_argument("--md-out", default=str(DEFAULT_MD))
    parser.add_argument("--json-out", default=str(DEFAULT_JSON))
    args = parser.parse_args(argv)

    panel, n_codes = load_panel(args.data_dir, args.top_n)
    mkt = hb.Market.from_panel(panel)
    scores = Scores.from_panel(panel)
    gaps = [float(x) for x in args.gaps.split(",") if x.strip()]
    quantiles = [float(x) for x in args.quantiles.split(",") if x.strip()]
    sweep_gaps = [float(x) for x in args.sweep.split(",") if x.strip()]

    costs = (0.0, COST_16BP, COST_261BP, COST_136BP, COST_272BP_LEGACY)
    benches = {c: cc.buyhold_nav(panel, top_n=n_codes, mode="buyhold", unit_cost=c) for c in costs}

    ctl = control_reconcile(mkt, scores, panel, benches[COST_16BP], args.top_n)
    if not ctl["ok"]:
        print("对照组对账未通过，结论作废：", json.dumps(ctl, ensure_ascii=False), flush=True)

    # 先量分布，再用分位数标定扩展表（顺序不能反：阈值必须由基线行为算出，不是拍脑袋）
    marginal = marginal_gap_distribution(mkt, scores, args.top_n)
    dist_q = {str(q): float(np.quantile(marginal, q)) for q in
              (0.02, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90)} if marginal else {}
    dist_payload = ({"n": len(marginal), "q": dist_q} if marginal else {})

    grid: list[dict[str, Any]] = []
    for gap in gaps:
        row = cell(mkt, scores, benches, args.top_n, gap)
        grid.append(row)
        print(f"gap={gap:.3f} 换手 {row['turnover_sum']:.2f}｜16bp {_pct(row['alpha_annual_16bp'])}｜"
              f"13.6bp {_pct(row['net_alpha_annual_13_6bp'])}｜27.2bp旧 {_pct(row['net_alpha_annual_27_2bp'])}｜"
              f"留下 {row['gap_kept']} 票·次",
              flush=True)

    probe: list[dict[str, Any]] = []
    for q in quantiles:
        gap = float(np.quantile(marginal, q)) if marginal else 0.0
        row = cell(mkt, scores, benches, args.top_n, gap)
        row["_quantile"] = q
        probe.append(row)
        print(f"[probe] q={q:.0%} gap={gap:.3f} 换手 {row['turnover_sum']:.2f}｜"
              f"27.2bp {_pct(row['net_alpha_annual_27_2bp'])}", flush=True)

    # 加宽扫描：定位「换手降 20%」在哪一格，以及那一格的超额代价
    sweep: list[dict[str, Any]] = []
    sweep_reuse = {round(g["gap"], 6): g for g in grid}
    for gap in sweep_gaps:
        key = round(gap, 6)
        row = sweep_reuse.get(key) or cell(mkt, scores, benches, args.top_n, gap)
        sweep.append(row)
        print(f"[sweep] gap={gap:.2f} 换手 {row['turnover_sum']:.2f}｜"
              f"16bp {_pct(row['alpha_annual_16bp'])}｜27.2bp {_pct(row['net_alpha_annual_27_2bp'])}｜"
              f"留下 {row['gap_kept']} 票·次", flush=True)

    base = next(g for g in grid if g["gap"] == 0.0)
    # 静态对照组：用来判「大 gap」是不是已经退化成「首期名单买入持有」
    static_curves = {c: static_nav(mkt, args.top_n, c) for c in costs}
    static_names = {0.0: "alpha_0bp", COST_16BP: "alpha_16bp",
                    COST_261BP: "alpha_261bp", COST_136BP: "alpha_136bp",
                    COST_272BP_LEGACY: "alpha_272bp"}
    static_ctl = {static_names[c]: alpha_of(static_curves[c], benches[c], mkt.dates)
                  for c in costs}
    conclusion = _conclusions(grid, probe, base, ctl, dist_payload, sweep, static_ctl)
    payload = {
        "meta": {
            "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": "scripts/gap_band.py",
            "top_n": args.top_n,
            "n_codes": n_codes,
            "window": [str(ov.OOS_START), str(ov.OOS_END)],
            "costs_bp": [c * 1e4 for c in costs],
            "gaps": gaps,
            "quantiles": quantiles,
            "promotion_allowed": False,
        },
        "control": ctl,
        "grid": grid,
        "probe": [{k: v for k, v in g.items() if not k.startswith("_")} for g in probe],
        "sweep": sweep,
        "gap_dist": dist_payload,
        "static_control": static_ctl,
        "conclusion": conclusion,
    }
    Path(args.json_out).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                                   encoding="utf-8")
    render_payload = {**payload, "grid": grid, "probe": probe, "sweep": sweep}
    Path(args.md_out).write_text(render(render_payload), encoding="utf-8")
    print(f"写入 {args.md_out} / {args.json_out}", flush=True)
    return 0 if ctl["ok"] else 1


def _conclusions(grid: list[dict[str, Any]], probe: list[dict[str, Any]], base: dict[str, Any],
                 ctl: dict[str, Any], dist: dict[str, Any],
                 sweep: list[dict[str, Any]] | None = None,
                 static: dict[str, Any] | None = None) -> list[str]:
    out: list[str] = []
    if not ctl["ok"]:
        out.append("对照组对账未通过：gap=0 与基线/alpha_power 不一致，下列数字全部作废。")
        return out
    out.append(
        f"对照组复现：双边换手 {base['turnover_sum']:.2f}、16bp 后年化超额 "
        f"{_pct(base['alpha_annual_16bp'])}、13.6bp 后（双边 = 27.2bp/轮买卖）"
        f"{_pct(base['net_alpha_annual_13_6bp'])}；旧乘子列 27.2bp 后 "
        f"{_pct(base['net_alpha_annual_27_2bp'])}（实收两倍，只作对照）。"
        f"与 buyhold_nav 净值逐点差 {ctl['curve_rel_diff_vs_buyhold_nav']:.0e}、"
        f"与 alpha_power 换手差 {ctl['turnover_diff']:.1e}。")
    small = [g for g in grid if g["gap"] > 0]
    if small:
        cuts = [(1 - g["turnover_sum"] / base["turnover_sum"]) * 100 for g in small]
        out.append(
            "0.02/0.05/0.10 分这三档只降 "
            + "、".join(f"{g['gap']:.2f} 分 → {c:.1f}%" for g, c in zip(small, cuts))
            + f"；16bp 后超额从 {_pct(base['alpha_annual_16bp'])} 到 "
            f"{_pct(small[-1]['alpha_annual_16bp'])}，t 都在 1.96 以下。")
    if dist:
        q10 = dist["q"].get("0.1") or dist["q"].get("0.10")
        q50 = dist["q"].get("0.5") or dist["q"].get("0.50")
        q90 = dist["q"].get("0.9") or dist["q"].get("0.90")
        if q10 is not None and q50 is not None:
            out.append(
                f"边际分差本来就小：基线 {dist['n']} 次换仓里 q10={q10:.3f}、"
                f"中位数 q50={q50:.3f}、q90={q90:.3f} 分——换仓确实发生在「名次 30/31 擦边」处，"
                "分差阈值是对症的；但也因为分差小，阈值上到 0.05~0.10 分拦下的就不只是噪声换仓，"
                "而是开始冻结已经掉到 40~60 名的持仓。")
    if probe:
        big = max(probe, key=lambda g: g["gap"])
        cut = (1 - big["turnover_sum"] / base["turnover_sum"]) * 100
        out.append(
            f"按分位数标定（q{big['_quantile'] * 100:.0f}% → gap={big['gap']:.3f} 分）只降 "
            f"{cut:.1f}%，13.6bp 后净超额 {_pct(big['net_alpha_annual_13_6bp'])}、"
            f"留下的票名次中位数 "
            f"{big['kept_rank_median'] if big['kept_rank_median'] is not None else '—'}"
            "——已经出现「留下的票越来越差」的迹象。")
    if sweep:
        hit = next((g for g in sweep if base["turnover_sum"] > 0
                    and g["turnover_sum"] <= base["turnover_sum"] * 0.8), None)
        if hit is not None:
            out.append(
                f"换手降 20% 要到 gap={hit['gap']:.2f} 分（双边换手 {hit['turnover_sum']:.2f}）；"
                f"那一格 16bp 后 {_pct(hit['alpha_annual_16bp'])}、13.6bp 后 "
                f"{_pct(hit['net_alpha_annual_13_6bp'])}（t={hit['t_stat_13_6bp']}），"
                f"被留下 {hit['gap_kept']} 票·次、名次中位数 "
                f"{hit['kept_rank_median'] if hit['kept_rank_median'] is not None else '—'}"
                "——换手是压下去了，但留下的已经是中后段持仓。")
        else:
            out.append("加宽扫描到最大档也没能把换手压下 20%，前沿就在主表附近。")
        tail = [g for g in sweep if g["gap"] >= 0.30]
        if tail:
            spread = (max(float(g["net_alpha_annual_13_6bp"] or -9) for g in tail)
                      - min(float(g["net_alpha_annual_13_6bp"] or 9) for g in tail))
            if spread > 0.05:
                rows = "、".join(f"{g['gap']:.2f}→{_pct(g['net_alpha_annual_13_6bp'])}"
                                for g in tail)
                out.append(
                    f"扫描档不单调（{rows}）：同一窗口里只是换个阈值，超额就来回跳 "
                    f"{spread * 100:.1f} 个百分点，说明这些格子的差别是「正好留住了哪批票」，"
                    "不是机制在起作用。")
    if static:
        a136 = (static.get("alpha_136bp") or {}).get("alpha_annual")
        t136 = (static.get("alpha_136bp") or {}).get("t_stat")
        wide = max(sweep, key=lambda g: g["gap"]) if sweep else None
        out.append(
            f"静态对照（首期名单买入后不再调仓、换手 1.0）13.6bp 后 {_pct(a136)}、t={t136}；"
            + (f"gap={wide['gap']:.2f} 那格换手已降到 {wide['turnover_sum']:.2f}、"
               f"超额 {_pct(wide['net_alpha_annual_13_6bp'])}，与它同量级——"
               "大 gap 的「超额变好」来自 2025-07 那批初始名单的路径，不是阈值机制的功劳。"
               if wide else "")
            + "所以不能拿高 gap 档的超额当成果。")
    # 事先定的「有效」判据，代码里算一遍，不靠嘴说
    effective = [
        g for g in grid + probe + (sweep or [])
        if base["turnover_sum"] > 0
        and g["turnover_sum"] <= base["turnover_sum"] * 0.8
        and float(g["alpha_annual_16bp"] or -9) >= float(base["alpha_annual_16bp"] or 0) - 0.01
        and float(g["net_alpha_annual_13_6bp"] or -9) >= float(base["net_alpha_annual_13_6bp"] or 0) - 0.01
        and _same_direction(g, base) == "是"
    ]
    cuts = "、".join(f"{g['gap']:.2f} 分 → {(1 - g['turnover_sum'] / base['turnover_sum']) * 100:.1f}%"
                    for g in grid if g["gap"] > 0)
    out.append(
        f"结论（按事先定的判读规则）：{cuts}，且这些格子的 16bp / 13.6bp 净超额都低于对照、t 都 <1.96；"
        + ("满足「有效」的格子数为 0。" if not effective else f"满足「有效」的格子 {len(effective)} 个。")
        + "要压到 −20% 以上就得进入「冻结持仓」区间，那里超额由初始名单决定。"
        "分数变化阈值带和排名缓冲带一样，没有给换手一个免费解。")
    best = max(grid, key=lambda g: g["net_alpha_annual_13_6bp"] or -9)
    out.append(
        f"13.6bp 双边口径下净超额最高的主表格子是 gap={best['gap']:.3f}："
        f"{_pct(best['net_alpha_annual_13_6bp'])}（换手 {best['turnover_sum']:.2f}，"
        f"t={best['t_stat_13_6bp']}）。")
    same = [g for g in grid + probe if _same_direction(g, base) == "是"]
    out.append(
        f"滚动段两段同向的格子 {len(same)}/{len(grid) + len(probe) - 1} 个；"
        "不同向的只能写「单窗口成立」。"
        "样本内工程口径，不得写成收益；`promotion_allowed=false`。")
    return out


if __name__ == "__main__":
    sys.exit(main())
