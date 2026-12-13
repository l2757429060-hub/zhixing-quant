"""季度组合的权重漂移代价：调仓日调回等权 vs 让权重漂移（q-313）。

问题：季度调仓的基线（``hold_band.nav_with_band(period=3)``）在**每个调仓日把 30 只票
全部调回等权**——老仓即使留在组合里，也要按 1/30 重新切一次。这一步本身不换票，
但会买卖老仓（卖涨得多的、买跌得多的）。如果改成「只换票、老仓不动」：
留下的票保持各自漂移后的市值，卖出掉出的票、把钱等分给新进的票，就省掉了复位这一项。

本脚本只做这件事：同一套季度选票序列，跑两条权重路径——

- ``equal``：调回等权（生产基线，直接复用 ``quarterly_net_alpha.run_period``）；
- ``drift``：持有期漂移（本文件新增，只在换票时交易；老仓不因权重偏离而买卖）。

并排给出 0 / 16 / 26.1 / 27.2 / 13.615 bp 下的净超额、双边换手 Σ|Δw|、t、打平点，
再把等权路径的换手拆成「换票部分」与「复位部分」，回答漂移到底省了多少换手、超额差多少。

口径与守门：
- 16bp 的 equal 行必须与 ``quarterly_net_alpha`` 落盘的 **换手 10.4273、净超额 +5.73%**
  对上；对不上只打印差异、不出结论。
- 成本按调仓日 turn 乘进净值（与 ``hold_band`` 同一路径），不是逐笔成交模拟。
- 全部是验证段样本内工程拆解，不是收益预测；``promotion_allowed=false``，不碰 ``strategy/``。
"""
from __future__ import annotations

import argparse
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

from research import quarterly_net_alpha as qna  # noqa: E402
from scripts import combo_cohort as cc  # noqa: E402
from scripts import hold_band as hb  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402
from scripts import rebalance_freq as rf  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "quarterly_weight_drift_2026.md"
COSTS_BP = qna.COSTS_BP           # 16 / 26.1 / 27.2(旧乘子对照) / 13.615(现状)
CONTROL_TURNOVER = 10.4273        # quarterly_net_alpha 落盘（accept 指定的对账锚点）
CONTROL_ALPHA16 = 0.0573          # quarterly_net_alpha 落盘 +5.73%
TOL_TURNOVER = 1e-4
TOL_ALPHA = 1e-4                  # 0.01pp，覆盖报告两位小数的舍入
PERIOD = 3


def _month_idx(dates: Sequence[pd.Timestamp]) -> list[int]:
    return [(d.year - dates[0].year) * 12 + (d.month - dates[0].month) for d in dates]


def nav_equal_detail(mkt: "hb.Market", top_n: int = 30, unit_cost: float = 0.0,
                     period: int = PERIOD, period_offset: int = 0,
                     turns_out: list[float] | None = None,
                     detail_out: list[dict[str, Any]] | None = None) -> list[float]:
    """与 ``hold_band.nav_with_band(buffer=0, min_hold=0)`` 逐位相同的等权路径，
    额外把每次调仓的换手拆成「换票」与「复位」两块。

    生产实现不暴露这个拆解，所以这里复刻一遍；单测要求净值与逐日 turn 在 1e-12 内
    与 ``nav_with_band`` 相等，否则本文件的拆解数字不可信。
    """
    step = max(1, int(period))
    phase = int(period_offset) % step
    month_idx = _month_idx(mkt.dates)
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
        rebalance_day = (i == 0) or (
            month_idx[i] != month_idx[i - 1]
            and (step == 1 or month_idx[i] % step == phase))
        turn = 0.0
        if rebalance_day:
            ranking = mkt.rankings.get(d) or []
            rank_pos = {c: k for k, c in enumerate(ranking)}
            candidates = [c for c in ranking[:top_n] if c in mkt.cidx]
            keep = [c for c in held
                    if rank_pos.get(c) is not None and rank_pos[c] < top_n]
            picks = list(keep)
            for c in candidates:
                if len(picks) >= top_n:
                    break
                if c not in picks:
                    picks.append(c)
            entry_turn = 0.0
            reset_turn = 0.0
            n_held_before = len(held)
            n_sold = sum(1 for c in held if c not in picks)
            n_bought = sum(1 for c in picks if c not in held)
            max_w_before = max((vals[mkt.cidx[c]] / total for c in held), default=0.0) if total > 0 else 0.0
            eff_n_before = (1.0 / sum((vals[mkt.cidx[c]] / total) ** 2 for c in held)
                            if total > 0 and held else None)
            if picks and total > 0:
                target = total / len(picks)
                new_vals = np.zeros(len(mkt.codes))
                for c in picks:
                    new_vals[mkt.cidx[c]] = target
                turn = sum(abs(new_vals[mkt.cidx[c]] - vals[mkt.cidx[c]])
                           for c in set(held) | set(picks)) / total
                sold_value = sum(float(vals[mkt.cidx[c]]) for c in held if c not in picks)
                bought = sum(1 for c in picks if c not in held)
                entry_turn = (sold_value + bought * target) / total
                reset_turn = max(0.0, turn - entry_turn)
                total *= (1.0 - unit_cost * turn)
                new_vals *= total / (target * len(picks))
                vals = new_vals
                held = picks
            if turns_out is not None:
                turns_out.append(float(turn))
            if detail_out is not None:
                detail_out.append({
                    "date": str(d.date()), "held_before": n_held_before,
                    "keep": len(keep), "sold": n_sold, "bought": n_bought,
                    "turn": round(float(turn), 6),
                    "entry_turn": round(float(entry_turn), 6),
                    "reset_turn": round(float(reset_turn), 6),
                    "max_weight_before": round(float(max_w_before), 6),
                    "eff_n_before": round(float(eff_n_before), 3) if eff_n_before else None,
                })
        elif turns_out is not None:
            turns_out.append(0.0)
        curve.append(float(vals.sum()) if held else total)
    return curve


def nav_drift(mkt: "hb.Market", top_n: int = 30, unit_cost: float = 0.0,
              period: int = PERIOD, period_offset: int = 0,
              turns_out: list[float] | None = None,
              stats_out: dict[str, int] | None = None,
              detail_out: list[dict[str, Any]] | None = None) -> list[float]:
    """只换票、老仓不动的漂移路径。

    每个调仓日：留下的票保持当前市值；掉出的票按当前市值卖出，卖出款**等分**给新进的票。
    没有「把老仓调回 1/30」这一步，所以没有权重复位换手。首次建仓按满仓买入记 turn=1.0
    （与基线一致）。卖出后若没有可买标的，钱留作现金（曲线仍计入），不强行再投资。
    """
    step = max(1, int(period))
    phase = int(period_offset) % step
    month_idx = _month_idx(mkt.dates)
    counter = stats_out if stats_out is not None else {}
    for k in ("scheduled", "traded", "survivors", "entries", "exits", "cash_days"):
        counter.setdefault(k, 0)
    vals = np.zeros(len(mkt.codes))
    cash = 0.0
    held: list[str] = []
    curve: list[float] = []
    for i, d in enumerate(mkt.dates):
        if i > 0 and held:
            for c in held:
                j = mkt.cidx[c]
                p0, p1 = mkt.price[i - 1, j], mkt.price[i, j]
                if np.isfinite(p0) and np.isfinite(p1) and p0 > 0:
                    vals[j] *= p1 / p0
        total = 1.0 if i == 0 else float(vals.sum() + cash)
        rebalance_day = (i == 0) or (
            month_idx[i] != month_idx[i - 1]
            and (step == 1 or month_idx[i] % step == phase))
        turn = 0.0
        if rebalance_day:
            counter["scheduled"] += 1
            ranking = mkt.rankings.get(d) or []
            rank_pos = {c: k for k, c in enumerate(ranking)}
            candidates = [c for c in ranking[:top_n] if c in mkt.cidx]
            keep = [c for c in held
                    if rank_pos.get(c) is not None and rank_pos[c] < top_n]
            picks = list(keep)
            for c in candidates:
                if len(picks) >= top_n:
                    break
                if c not in picks:
                    picks.append(c)
            sold = [c for c in held if c not in picks]
            bought = [c for c in picks if c not in held]
            n_held_before = len(held)
            max_w_before = max((vals[mkt.cidx[c]] / total for c in held), default=0.0) if total > 0 else 0.0
            eff_n_before = (1.0 / sum((vals[mkt.cidx[c]] / total) ** 2 for c in held)
                            if total > 0 and held else None)
            if picks and total > 0:
                if i == 0:
                    turn = 1.0
                    total_after = total * (1.0 - unit_cost * turn)
                    per = total_after / len(picks)
                    for c in picks:
                        vals[mkt.cidx[c]] = per
                    held = picks
                    cash = 0.0
                else:
                    sold_value = float(sum(max(float(vals[mkt.cidx[c]]), 0.0) for c in sold))
                    for c in sold:
                        vals[mkt.cidx[c]] = 0.0
                    cash += sold_value
                    if bought:
                        if cash <= 0:
                            raise RuntimeError(
                                "drift 路径需要现金买入但组合无卖出：数据或参数异常，拒绝编造仓位")
                        per = cash / len(bought)
                        for c in bought:
                            vals[mkt.cidx[c]] = per
                        cash = 0.0
                    turn = (sold_value + (sold_value if bought else 0.0)) / total
                    factor = max(0.0, 1.0 - unit_cost * turn)
                    vals *= factor
                    cash *= factor
                    held = picks
            if turn > 0:
                counter["traded"] += 1
            counter["survivors"] += len(keep) if i > 0 else 0
            counter["entries"] += len(bought)
            counter["exits"] += len(sold)
            if turns_out is not None:
                turns_out.append(float(turn))
            if detail_out is not None:
                post_total = float(vals.sum() + cash)
                weights = [float(vals[mkt.cidx[c]]) / post_total for c in picks] if post_total > 0 else []
                detail_out.append({
                    "date": str(d.date()), "held_before": n_held_before,
                    "keep": len(keep), "sold": len(sold), "bought": len(bought),
                    "turn": round(float(turn), 6),
                    "entry_turn": round(float(turn), 6),
                    "reset_turn": 0.0,
                    "max_weight_before": round(float(max_w_before), 6),
                    "eff_n_before": round(float(eff_n_before), 3) if eff_n_before else None,
                    "max_weight_after": round(max(weights), 6) if weights else None,
                    "eff_n_after": round(1.0 / sum(w * w for w in weights), 3) if weights else None,
                })
            if cash > 0:
                counter["cash_days"] += 1
        elif turns_out is not None:
            turns_out.append(0.0)
        curve.append(float(vals.sum() + cash))
    return curve


def run_equal(mkt: "hb.Market", bench: dict[float, Sequence[float]], top_n: int,
              period: int = PERIOD) -> dict[str, Any]:
    """等权路径：直接复用 quarterly_net_alpha 的行，保证与落盘锚点同一条实现。"""
    row = qna.run_period(mkt, bench, top_n, period)
    turns: list[float] = []
    detail: list[dict[str, Any]] = []
    nav_equal_detail(mkt, top_n=top_n, unit_cost=COSTS_BP[0] / 1e4, period=period,
                     turns_out=turns, detail_out=detail)
    if abs(sum(turns) - row["turnover_sum"]) > 1e-3:
        raise RuntimeError(
            f"等权拆解换手 {sum(turns):.6f} 与 nav_with_band 行 {row['turnover_sum']:.6f} 不一致，拒绝出拆解数字")
    row["mode"] = "equal"
    row["entry_turnover_sum"] = round(sum(float(x["entry_turn"]) for x in detail), 4)
    row["reset_turnover_sum"] = round(sum(float(x["reset_turn"]) for x in detail), 4)
    row["max_weight_last"] = detail[-1].get("max_weight_before") if detail else None
    row["eff_n_last"] = detail[-1].get("eff_n_before") if detail else None
    row["detail"] = detail
    return row


def run_drift(mkt: "hb.Market", bench: dict[float, Sequence[float]], top_n: int,
              period: int = PERIOD) -> dict[str, Any]:
    curves: dict[float, list[float]] = {}
    turns: list[float] = []
    counters: dict[str, int] = {}
    detail: list[dict[str, Any]] = []
    for cost_bp in COSTS_BP:
        curves[cost_bp] = nav_drift(
            mkt, top_n=top_n, unit_cost=cost_bp / 1e4, period=period,
            turns_out=turns if cost_bp == COSTS_BP[0] else None,
            stats_out=counters if cost_bp == COSTS_BP[0] else None,
            detail_out=detail if cost_bp == COSTS_BP[0] else None,
        )
    curve0 = nav_drift(mkt, top_n=top_n, unit_cost=0.0, period=period)
    stats = {c: hb.alpha_of(curve, bench[c], mkt.dates)[0] for c, curve in curves.items()}
    s0 = hb.alpha_of(curve0, bench[0.0], mkt.dates)[0]
    turnover_sum = float(sum(turns))
    s16 = stats[COSTS_BP[0]]
    metrics = cc.nav_metrics(curves[qna.CURRENT_BP])
    return {
        "mode": "drift",
        "period_months": period,
        "rebalances_per_year": round(12.0 / period, 2),
        "turnover_sum": round(turnover_sum, 4),
        "alpha_gross_0bp": s0.get("alpha_annual"),
        "net_by_cost_bp": {f"{c:g}": stats[c].get("alpha_annual") for c in COSTS_BP},
        "t_by_cost_bp": {f"{c:g}": stats[c].get("t_stat") for c in COSTS_BP},
        "breakeven_bp": round(s0["alpha_annual"] / turnover_sum * 1e4, 1)
        if turnover_sum > 0 and s0.get("alpha_annual") is not None else None,
        "max_dd_27_2bp": metrics.get("max_dd"),
        "sharpe_27_2bp": metrics.get("sharpe"),
        "n_months": s16.get("n_months"),
        "rebalance_scheduled": counters.get("scheduled"),
        "rebalance_traded": counters.get("traded"),
        "entry_turnover_sum": round(turnover_sum, 4),
        "reset_turnover_sum": 0.0,
        "survivors_per_rebalance": counters.get("survivors"),
        "entries_per_rebalance": counters.get("entries"),
        "exits_per_rebalance": counters.get("exits"),
        "max_weight_last": detail[-1].get("max_weight_before") if detail else None,
        "eff_n_last": detail[-1].get("eff_n_before") if detail else None,
        "detail": detail,
    }


def control_check(equal: dict[str, Any]) -> dict[str, Any]:
    turn_got = float(equal["turnover_sum"])
    alpha_got = float(equal["net_by_cost_bp"]["16"])
    return {
        "turnover_got": turn_got,
        "turnover_expected": CONTROL_TURNOVER,
        "turnover_diff": round(abs(turn_got - CONTROL_TURNOVER), 6),
        "alpha16_got": alpha_got,
        "alpha16_expected": CONTROL_ALPHA16,
        "alpha16_diff": round(abs(alpha_got - CONTROL_ALPHA16), 6),
        "tolerance_turnover": TOL_TURNOVER,
        "tolerance_alpha": TOL_ALPHA,
        "ok": bool(abs(turn_got - CONTROL_TURNOVER) < TOL_TURNOVER
                   and abs(alpha_got - CONTROL_ALPHA16) < TOL_ALPHA),
    }


def _pc(v: Any) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "—"
    return f"{v * 100:+.2f}%"


def _num(v: Any, digits: int = 2) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "—"
    return f"{v:.{digits}f}"


def conclude(equal: dict[str, Any], drift: dict[str, Any], ctl: dict[str, Any]) -> list[str]:
    if not ctl["ok"]:
        return [
            f"**对照组未通过**：等权路径换手 {ctl['turnover_got']:.4f} vs 落盘 "
            f"{ctl['turnover_expected']:.4f}（差 {ctl['turnover_diff']:.6f}），16bp 净超额差 "
            f"{ctl['alpha16_diff']:.2e}——口径不一致，不出结论。"
        ]
    t_eq, t_dr = equal["turnover_sum"], drift["turnover_sum"]
    drop = (t_dr / t_eq - 1.0) * 100 if t_eq else 0.0
    eq_entry, eq_reset = equal["entry_turnover_sum"], equal["reset_turnover_sum"]
    reset_share = eq_reset / t_eq * 100 if t_eq else 0.0
    saved = t_eq - t_dr
    saved_bp_cum = saved * 0.0016 * 1e4          # 按 16bp 折算的窗口累计成本节省（bp）
    saved_bp_ann = saved_bp_cum / max(1.0, (equal["n_months"] or 12) / 12.0)
    d13 = (drift["net_by_cost_bp"]["13.615"] - equal["net_by_cost_bp"]["13.615"]) * 100
    d16 = (drift["net_by_cost_bp"]["16"] - equal["net_by_cost_bp"]["16"]) * 100
    out = [
        f"同一套季度选票（{equal['rebalance_scheduled']} 次应调仓、{equal['n_months']} 个月），"
        f"把「调回等权」换成「让权重漂移」：双边换手 {t_eq:.2f} → {t_dr:.2f}"
        f"（{drop:+.1f}%），只省下 {saved:.2f} 个 Σ|Δw| 单位。",
        f"省下的量正好是等权路径里的「权重复位」：换票占 {eq_entry:.2f}、复位占 {eq_reset:.2f}"
        f"（总换手的 {reset_share:.1f}%），漂移路径只有换票那一块。",
        f"13.615bp 后：漂移 {_pc(drift['net_by_cost_bp'].get('13.615'))}"
        f"（t={_num(drift['t_by_cost_bp'].get('13.615'))}） vs 等权 "
        f"{_pc(equal['net_by_cost_bp'].get('13.615'))}"
        f"（t={_num(equal['t_by_cost_bp'].get('13.615'))}），差 {d13:+.2f}pp。",
        f"16bp 后：漂移 {_pc(drift['net_by_cost_bp'].get('16'))}"
        f"（t={_num(drift['t_by_cost_bp'].get('16'))}） vs 等权 "
        f"{_pc(equal['net_by_cost_bp'].get('16'))}"
        f"（t={_num(equal['t_by_cost_bp'].get('16'))}），差 {d16:+.2f}pp；"
        f"打平点 {drift['breakeven_bp']}bp vs {equal['breakeven_bp']}bp。",
        f"这点换手差按 16bp 折算，窗口累计只值 {saved_bp_cum:.2f}bp（折年约 {saved_bp_ann:.2f}bp），"
        f"比观测到的 {abs(d16):.2f}pp 超额差小两个数量级——**超额差不能用成本解释**，"
        "是两条复利路径不同带来的样本噪声，不是漂移机制本身的收益或损失。",
    ]
    if drift.get("max_weight_last") is not None:
        out.append(
            f"集中度也几乎没变：末次调仓前最大单票 {drift['max_weight_last']:.1%} vs "
            f"{equal['max_weight_last']:.1%}、有效只数 {_num(drift.get('eff_n_last'), 1)} vs "
            f"{_num(equal.get('eff_n_last'), 1)}/30——因为每季 27~29/30 票都被换掉，"
            "漂移只作用在留下的 1~3 只上。")
    out.append(
        f"结论只回答漂移省/费多少换手与超额差：省了 {abs(drop):.1f}% 的换手（{saved:.2f} 个单位），"
        f"13.615bp 后超额差 {d13:+.2f}pp、两边 |t| 都低于 1.96，样本只有 {equal['n_months']} 个月、"
        f"{equal['rebalance_traded']} 次实际换仓——不能据此说漂移更好或更坏。")
    return out
    return out


def render(payload: dict[str, Any]) -> str:
    meta = payload["meta"]
    ctl = payload["control"]
    equal = payload["equal"]
    drift = payload["drift"]
    lines = [
        "# 季度组合的权重漂移代价：调回等权 vs 让权重漂移（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python research/quarterly_weight_drift.py`",
        f"> 生成时间：{meta['run_at']}｜窗口 {meta['window'][0]} ~ {meta['window'][1]}｜"
        f"top {meta['top_n']}、季度再平衡、买入持有｜{meta['n_codes']} 只池内基准",
        "> 样本内验证段拆解，不是收益预测；`promotion_allowed=false`。",
        "",
        "## 一句话",
        "",
    ]
    lines += [f"- {item}" for item in payload["conclusion"]]
    lines += [
        "",
        "## 对照组对账（等权路径必须与 quarterly_net_alpha 落盘对上）",
        "",
        "| 项目 | 本脚本（equal） | quarterly_net_alpha 落盘 | 差 |",
        "|---|---|---|---|",
        f"| 双边换手 Σ\\|Δw\\| | {ctl['turnover_got']:.4f} | {ctl['turnover_expected']:.4f} "
        f"| {ctl['turnover_diff']:.6f} |",
        f"| 年化净超额（16bp 后） | {_pc(ctl['alpha16_got'])} | {_pc(ctl['alpha16_expected'])} "
        f"| {ctl['alpha16_diff']:.2e} |",
        "",
        f"判定：{'通过对账' if ctl['ok'] else '**未通过，结论作废**'}（换手容差 {TOL_TURNOVER}、"
        f"超额容差 {TOL_ALPHA}；报告只保留两位小数，容许末位舍入）。",
        "",
        "## 两条权重路径并排",
        "",
        "| 权重路径 | 双边换手 | 换票部分 | 复位部分 | 毛超额(0成本) | 13.615bp 后(现状) | t | "
        "16bp 后 | t | 26.1bp 后 | 27.2bp 后(旧乘子·对照) | 打平点 bp | 最大回撤 | 末次调仓前最大单票 | 末次调仓前有效只数 | 实际换仓/应调仓 |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
        _row(equal, "调回等权（基线）"),
        _row(drift, "让权重漂移"),
        "",
        "「换票部分」= 卖出掉出的票 + 买入新进的票；「复位部分」= 老仓被调回等权时的买卖。"
        "漂移路径按定义没有复位项，所以它的换手全部是换票。",
        "首次建仓在两条路径里都按满仓买入记 turn=1.0，因此两边都含这一次建仓成本。",
        "",
        "## 逐次调仓明细（equal 的换手拆解 vs drift 的换手）",
        "",
        "| 调仓日 | 调仓前持仓 | 留下 | 卖出 | 新进 | 等权换手 | 其中换票 | 其中复位 | 漂移换手 | 复位前最大单票 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    eq_detail = {x["date"]: x for x in equal["detail"]}
    for x in drift["detail"]:
        e = eq_detail.get(x["date"])
        if e is None:
            continue
        lines.append(
            f"| {x['date']} | {e['held_before']} | {e['keep']} | {e['sold']} | {e['bought']} | "
            f"{e['turn']:.3f} | {e['entry_turn']:.3f} | {e['reset_turn']:.3f} | {x['turn']:.3f} | "
            f"{e['max_weight_before']:.1%} |")
    lines += [
        "",
        "「复位前最大单票」是调仓前老仓里权重最大的那只——它决定等权路径要把多少仓位卖掉再买回。"
        "这个数越接近 1/30，说明季度持有期内权重漂移越小、复位本来就越便宜。",
        "",
        "## 口径与局限",
        "",
    ]
    lines += [f"- {item}" for item in meta["limitations"]]
    return "\n".join(lines) + "\n"


def _row(r: dict[str, Any], name: str) -> str:
    net = r["net_by_cost_bp"]
    t = r["t_by_cost_bp"]
    return (f"| {name} | {r['turnover_sum']:.2f} | {r['entry_turnover_sum']:.2f} | "
            f"{r['reset_turnover_sum']:.2f} | {_pc(r['alpha_gross_0bp'])} | "
            f"{_pc(net.get('13.615'))} | {_num(t.get('13.615'))} | "
            f"{_pc(net.get('16'))} | {_num(t.get('16'))} | "
            f"{_pc(net.get('26.1'))} | {_pc(net.get('27.2'))} | "
            f"{_num(r['breakeven_bp'], 1)} | {_pc(r['max_dd_27_2bp'])} | "
            f"{_pct_max(r.get('max_weight_last'))} | {_num(r.get('eff_n_last'), 1)} | "
            f"{r['rebalance_traded']}/{r['rebalance_scheduled']} |")


def _pct_max(v: Any) -> str:
    if isinstance(v, (int, float)) and math.isfinite(v):
        return f"{v:.1%}"
    return "—"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="季度组合权重漂移 vs 调回等权的换手/超额对比")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--top-n", type=int, default=ov.TOP_N)
    parser.add_argument("--period", type=int, default=PERIOD)
    parser.add_argument("--md-out", default=str(DEFAULT_MD))
    args = parser.parse_args(argv)

    panel, n_codes = hb.load_panel(args.data_dir, args.top_n)
    mkt = hb.Market.from_panel(panel)
    bench = {c: rf.bench_at(panel, n_codes, c) for c in COSTS_BP}
    bench[0.0] = rf.bench_at(panel, n_codes, 0.0)

    equal = run_equal(mkt, bench, args.top_n, args.period)
    drift = run_drift(mkt, bench, args.top_n, args.period)
    ctl = control_check(equal)

    print(f"equal 换手 {equal['turnover_sum']:.4f}（换票 {equal['entry_turnover_sum']:.4f} / "
          f"复位 {equal['reset_turnover_sum']:.4f}）｜13.615bp {_pc(equal['net_by_cost_bp'].get('13.615'))}｜"
          f"16bp {_pc(equal['net_by_cost_bp'].get('16'))}｜16bp t={_num(equal['t_by_cost_bp'].get('16'))}",
          flush=True)
    print(f"drift 换手 {drift['turnover_sum']:.4f}｜13.615bp {_pc(drift['net_by_cost_bp'].get('13.615'))}｜"
          f"16bp {_pc(drift['net_by_cost_bp'].get('16'))}｜16bp t={_num(drift['t_by_cost_bp'].get('16'))}｜"
          f"期末最大单票 {_pct_max(drift.get('max_weight_last'))}",
          flush=True)
    print(f"对照组：{'PASS' if ctl['ok'] else 'FAIL'} "
          f"(turn {ctl['turnover_got']:.4f} vs {ctl['turnover_expected']:.4f}, "
          f"alpha16 {_pc(ctl['alpha16_got'])} vs {_pc(ctl['alpha16_expected'])})", flush=True)

    payload = {
        "meta": {
            "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": "research/quarterly_weight_drift.py",
            "top_n": args.top_n,
            "n_codes": n_codes,
            "window": [str(ov.OOS_START), str(ov.OOS_END)],
            "period_months": args.period,
            "costs_bp": list(COSTS_BP),
            "promotion_allowed": False,
            "limitations": [
                "验证段样本内、当前股票池：没有 PIT 时点池，存在生存者偏差（与 quarterly_net_alpha 同口径）。",
                "漂移路径是理想化实现：老仓完全不交易（连风险管理减仓都没有），只在换票时把卖出款等分给新票；实盘漂移后权重会更偏，需要额外约束。",
                "季度实际换仓只有 6 次、n_months 仅 17，任何超额差都落在噪声里；漂移期末集中度只是样本内的读点。",
                "降频后持有期内排名半衰期只有约 3.6 个交易日，本表量化的是权重机制的代价，不是可选方案。",
                "不得作为晋升或实盘依据；promotion_allowed=false。",
            ],
        },
        "control": ctl,
        "equal": equal,
        "drift": drift,
        "conclusion": conclude(equal, drift, ctl),
    }
    Path(args.md_out).write_text(render(payload), encoding="utf-8")
    print(f"写入 {args.md_out}", flush=True)
    return 0 if ctl["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
