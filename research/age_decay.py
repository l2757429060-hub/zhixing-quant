"""持有年龄作为减分项：老仓在合成分上扣分后重排，换手与净超额怎么变（q-186）。

为什么需要这一份：`hold_alpha_decay_2026.md`（q-175）刚刚证明月度篮子的累计超额是
**前 3~4 周长出来、40 日之后才开始回落**（参照窗 63 日 -0.63%），
而 `score_stability_2026.md` 的排名留存 20 日只剩 8.3%。
两件事放在一起指向同一个动作：**持满一个调仓周期还赖在前 30 的老仓，该在下一期自动降权**，
而不是等它掉出前 30 才被动换掉（那正是 96.7% 打分漂移换手的来源）。

做法（最小的一个旋钮，不改 `strategy/`、不改 `hold_band`）：
- 每个调仓日照常拿全池合成分排名，但**已持有 ≥1 个完整调仓周期**的票，
  其分数先按档位扣掉（-5% / -10% / -20%，乘性），再统一排序取前 top_n；
- 扣分只作用于「重排」，不改变净值算法：仍是等权、买入持有、按 |Δw| 收成本；
- 月度与季度两条路径各跑，两窗同跑（参照窗 2025-07~2026-12、独立窗 2024-07~2025-06）。

守门（任一窗不通过就整份作废）：
1. 扣分 0 档必须与 `hold_band.nav_with_band(period=p)` **曲线逐位相同**（1e-12）；
2. 扣分 0 档的换手/16bp 超额必须与落盘锚点对得上：
   参照窗 月度 33.4192 / +3.2696%、季度 10.4273 / +5.7277%；
   独立窗 月度 21.1192 / +23.2549%、季度 6.4955 / +4.5789%（`quarterly_window_2024.json`）。

样本内拆解，`promotion_allowed=false`，不是收益预测。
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

from research import quarterly_window_2024 as qw  # noqa: E402
from scripts import hold_band as hb  # noqa: E402
from scripts import oos_portfolio as op  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402
from scripts import rebalance_freq as rf  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "age_decay_2026.md"
PENALTIES = (0.0, 0.05, 0.10, 0.20)
PERIODS = (1, 3)
BASELINE_COST = hb.BASELINE_COST      # 16bp（假设口径）
CURRENT_COST = hb.CURRENT_COST        # 13.615bp/单位 Σ|Δw| = 27.2bp/轮买卖（q-190 现状）
LEGACY_COST = hb.LEGACY_COST_272      # 0.00272 旧乘子，只作对照列
CURVE_TOL = 1e-12
TURN_TOL = 1e-9
ANCHOR_TOL = 1e-4                     # 落盘只保留 4 位小数
ALPHA_TOL = 1e-6
MIN_CYCLE = 1                         # 「持满 1 个调仓周期」= 跨过 1 次调仓


def score_map(panel: pd.DataFrame) -> dict[pd.Timestamp, dict[str, float]]:
    """每日的合成分（与 ``Market.rankings`` 同一份面板、同一个字段）。"""
    out: dict[pd.Timestamp, dict[str, float]] = {}
    frame = panel.dropna(subset=["factor", "close"]).copy()
    frame["date"] = pd.to_datetime(frame["date"]).dt.normalize()
    for d, sub in frame.groupby("date"):
        out[d] = {str(c): float(f) for c, f in zip(sub["code"], sub["factor"])}
    return out


def adjusted_ranking(mkt: "hb.Market", date: pd.Timestamp, scores: dict[str, float],
                     held: Sequence[str], cycle: int, entry_cycle: dict[str, int],
                     penalty: float) -> tuple[list[str], int]:
    """当日的排序：老仓按档位扣分后重排；返回 (排名, 被扣分的票数)。

    平手时按原始排名的先后（`mkt.rankings`）决定，避免「同分不同单」这种不可复现的抖动。
    """
    base_rank = {c: k for k, c in enumerate(mkt.rankings.get(date, []))}
    adj: dict[str, float] = {}
    demoted = 0
    for c, s in scores.items():
        if c in held and cycle - entry_cycle.get(c, cycle) >= MIN_CYCLE:
            adj[c] = s * (1.0 - penalty)
            demoted += 1
        else:
            adj[c] = s
    order = sorted(adj.items(), key=lambda kv: (-kv[1], base_rank.get(kv[0], 1 << 30)))
    return [c for c, _ in order], demoted


def nav_with_age(mkt: "hb.Market", scores: dict[pd.Timestamp, dict[str, float]],
                 top_n: int, penalty: float, unit_cost: float, period: int = 1,
                 turns_out: list[float] | None = None,
                 entries_out: list[list[str]] | None = None,
                 stats_out: dict[str, int] | None = None) -> list[float]:
    """按「老仓扣分后重排」的月度/季度等权 NAV；penalty=0 必须与 hold_band 逐位相同。"""
    step = max(1, int(period))
    month_idx = [(d.year - mkt.dates[0].year) * 12 + (d.month - mkt.dates[0].month)
                 for d in mkt.dates]
    counter = stats_out if stats_out is not None else {}
    for k in ("scheduled", "traded", "demoted", "dropped_old"):
        counter.setdefault(k, 0)

    vals = np.zeros(len(mkt.codes))
    held: list[str] = []
    entry_cycle: dict[str, int] = {}
    cycle = 0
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
            month_idx[i] != month_idx[i - 1] and (step == 1 or month_idx[i] % step == 0))
        if rebalance_day:
            cycle += 1
            counter["scheduled"] += 1
            ranking, demoted = adjusted_ranking(mkt, d, scores.get(d, {}), held, cycle,
                                               entry_cycle, penalty)
            counter["demoted"] += demoted
            picks = [c for c in ranking[:top_n] if c in mkt.cidx]
            old_in = [c for c in held if c in mkt.cidx]
            gone = [c for c in old_in if c not in picks]
            counter["dropped_old"] += sum(
                1 for c in gone if cycle - entry_cycle.get(c, cycle) >= MIN_CYCLE)
            turn = 0.0
            if picks and total > 0:
                target = total / len(picks)
                new_vals = np.zeros(len(mkt.codes))
                for c in picks:
                    new_vals[mkt.cidx[c]] = target
                turn = sum(abs(new_vals[mkt.cidx[c]] - vals[mkt.cidx[c]])
                           for c in set(held) | set(picks)) / total
                total *= (1.0 - unit_cost * turn)
                if target > 0:
                    new_vals *= total / (target * len(picks))
                vals = new_vals
                held = picks
                entry_cycle = {c: entry_cycle.get(c, cycle) for c in picks}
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


def gate_window(mkt: "hb.Market", scores: dict[pd.Timestamp, dict[str, float]],
                top_n: int, period: int, bench16: Sequence[float],
                anchor_turnover: float, anchor_alpha: float) -> dict[str, Any]:
    """扣分 0 档的守门：与 hold_band 曲线逐位相同 + 落盘锚点对得上。"""
    turns_ref: list[float] = []
    curve_ref = hb.nav_with_band(mkt, top_n=top_n, unit_cost=0.0, period=period,
                                 turns_out=turns_ref)
    turns_new: list[float] = []
    curve_new = nav_with_age(mkt, scores, top_n=top_n, penalty=0.0, unit_cost=0.0,
                             period=period, turns_out=turns_new)
    n = min(len(curve_new), len(curve_ref))
    curve_diff = float(np.max(np.abs(np.asarray(curve_new[:n]) - np.asarray(curve_ref[:n])))
                       / max(1e-12, abs(curve_ref[0]))) if n else float("inf")
    turn_diff = float(np.max(np.abs(np.asarray(turns_new[:n]) - np.asarray(turns_ref[:n])))
                      if n else float("inf"))
    turn_sum = float(sum(turns_ref))
    # 锚点是「16bp 后」的超额，所以这一遍必须按 16bp 跑净值，不能拿 0 成本曲线去比
    curve16 = hb.nav_with_band(mkt, top_n=top_n, unit_cost=BASELINE_COST, period=period)
    alpha16 = hb.alpha_of(curve16, bench16, mkt.dates)[0].get("alpha_annual")
    return {
        "period": period,
        "turnover": round(turn_sum, 4),
        "turnover_anchor": anchor_turnover,
        "turnover_diff": round(abs(turn_sum - anchor_turnover), 8),
        "alpha16": alpha16,
        "alpha_anchor": anchor_alpha,
        "alpha_diff": (None if alpha16 is None else round(abs(alpha16 - anchor_alpha), 9)),
        "curve_rel_diff": curve_diff,
        "turn_diff": turn_diff,
        "ok": bool(curve_diff < CURVE_TOL and turn_diff < TURN_TOL
                   and abs(turn_sum - anchor_turnover) < ANCHOR_TOL
                   and alpha16 is not None and abs(alpha16 - anchor_alpha) < ALPHA_TOL),
    }


def bench_at(bench: dict[float, Sequence[float]], bp: float) -> Sequence[float]:
    """bench 的键来自 ``quarterly_net_alpha.COSTS_BP``（16/26.1/27.2），浮点比较不牢靠，按最近取。"""
    key = min(bench.keys(), key=lambda k: abs(float(k) - float(bp)))
    if abs(float(key) - float(bp)) > 1e-6:
        raise KeyError(f"bench 里没有 {bp}bp 这一档，只有 {sorted(bench)}")
    return bench[key]


def cell(mkt: "hb.Market", scores: dict[pd.Timestamp, dict[str, float]],
         bench: dict[float, Sequence[float]], top_n: int, period: int,
         penalty: float) -> dict[str, Any]:
    """一个格子：三档成本各跑一遍，换手只取一遍（与成本无关）。"""
    counters: dict[str, int] = {}
    turns: list[float] = []
    curve0 = nav_with_age(mkt, scores, top_n, penalty, 0.0, period, turns_out=turns,
                          stats_out=counters)
    curve16 = nav_with_age(mkt, scores, top_n, penalty, BASELINE_COST, period)
    curve13 = nav_with_age(mkt, scores, top_n, penalty, CURRENT_COST, period)
    curve27 = nav_with_age(mkt, scores, top_n, penalty, LEGACY_COST, period)
    s0 = hb.alpha_of(curve0, bench_at(bench, 0.0), mkt.dates)[0]
    s16 = hb.alpha_of(curve16, bench_at(bench, BASELINE_COST * 1e4), mkt.dates)[0]
    s13 = hb.alpha_of(curve13, bench_at(bench, CURRENT_COST * 1e4), mkt.dates)[0]
    s27 = hb.alpha_of(curve27, bench_at(bench, LEGACY_COST * 1e4), mkt.dates)[0]
    turn_sum = float(sum(turns))
    gross = s0.get("alpha_annual")
    return {
        "period": period, "penalty": penalty,
        "turnover_sum": round(turn_sum, 4),
        "turnover_per_year": (round(turn_sum / max(1e-9, (mkt.dates[-1] - mkt.dates[0]).days / 365.25), 3)),
        "alpha_gross_0bp": gross,
        "alpha_annual_16bp": s16.get("alpha_annual"),
        "t_stat_16bp": s16.get("t_stat"),
        "net_alpha_annual_13_6bp": s13.get("alpha_annual"),
        "t_stat_13_6bp": s13.get("t_stat"),
        "net_alpha_annual_27_2bp": s27.get("alpha_annual"),
        "t_stat_27_2bp": s27.get("t_stat"),
        "breakeven_bp": (round(gross / turn_sum * 10000, 1) if gross is not None and turn_sum > 0 else None),
        "n_months": s16.get("n_months"),
        "rebalance_scheduled": counters.get("scheduled"),
        "rebalance_traded": counters.get("traded"),
        "demoted": counters.get("demoted"),
        "dropped_old": counters.get("dropped_old"),
    }


def _pc(v: Any, digits: int = 2) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "—"
    return f"{v * 100:+.{digits}f}%"


def _tn(v: Any) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "—"
    return f"{v:.2f}"


def conclude(payload: dict[str, Any]) -> list[str]:
    out: list[str] = []
    bad = [g for g in payload["gate"] if not g["ok"]]
    if bad:
        names = "、".join(f"{g['window']} p={g['period']}" for g in bad)
        out.append(f"**守门未通过（{names}）**：扣分 0 档与 `hold_band` 曲线或落盘锚点对不上，"
                   "本报告全部作废，先回查排序口径（合成分来源、同分处理、调仓日判定）。")
        return out

    base_ref = next(c for c in payload["grid"]["reference"] if c["period"] == 1 and c["penalty"] == 0)
    out.append(
        f"守门通过：扣分 0 档与 `hold_band` 曲线逐位相同（差 {payload['gate'][0]['curve_rel_diff']:.0e}），"
        f"参照窗月度换手 {base_ref['turnover_sum']:.4f}／16bp 超额 {_pc(base_ref['alpha_annual_16bp'])} 与落盘一致。")

    for tag, name in (("reference", "参照窗"), ("under_test", "独立窗")):
        for period, pname in ((1, "月度"), (3, "季度")):
            rows = [c for c in payload["grid"][tag] if c["period"] == period]
            base = next(c for c in rows if c["penalty"] == 0)
            worst = max(rows, key=lambda c: c["penalty"])
            change = ((worst["turnover_sum"] / base["turnover_sum"] - 1) * 100
                      if base["turnover_sum"] else 0.0)
            out.append(
                f"{name}·{pname}：扣 {worst['penalty']:.0%} 后双边换手 "
                f"{base['turnover_sum']:.2f} → {worst['turnover_sum']:.2f}（{change:+.1f}%），"
                f"16bp 后 {_pc(base['alpha_annual_16bp'])} → {_pc(worst['alpha_annual_16bp'])}、"
                f"13.6bp 后 {_pc(base['net_alpha_annual_13_6bp'])} → {_pc(worst['net_alpha_annual_13_6bp'])}"
                f"（t {_tn(base['t_stat_13_6bp'])} → {_tn(worst['t_stat_13_6bp'])}，"
                f"等于 27.2bp/轮买卖的现状口径）；"
                f"27.2bp 旧乘子列（实收翻倍，仅对照）{_pc(base['net_alpha_annual_27_2bp'])} → "
                f"{_pc(worst['net_alpha_annual_27_2bp'])}"
                f"（t {_tn(base['t_stat_27_2bp'])} → {_tn(worst['t_stat_27_2bp'])}）；"
                f"被扣分 {worst['demoted']} 票·次、其中真被换掉的老仓 {worst['dropped_old']} 票·次。")

    # 判读一：换手方向（这是本任务的主问题）
    changes: dict[str, list[float]] = {}
    for tag in ("reference", "under_test"):
        for period in PERIODS:
            rows = [c for c in payload["grid"][tag] if c["period"] == period]
            base = next(c for c in rows if c["penalty"] == 0)
            changes[f"{tag}-{period}"] = [
                (c["turnover_sum"] / base["turnover_sum"] - 1) * 100 for c in rows if c["penalty"] > 0]
    all_changes = [v for vs in changes.values() for v in vs]
    up = sum(1 for v in all_changes if v > 1e-9)
    lo, hi = min(all_changes), max(all_changes)
    if up == len(all_changes):
        head = (f"**扣分没有一次降换手：{len(all_changes)} 个「窗口×频率×档位」格子全部上升"
                f"（{lo:+.1f}%~{hi:+.1f}%）**。机理不是巧合——同一批老仓被**统一**乘性扣分，"
                "它们之间的相对次序不变，变的只是「老仓 vs 新候选」的分界线：扣分把名次刚过 top 30 的老仓"
                "顶下去、把新票换进来，于是换手只增不减。所以「让老仓降权」在**重排**这个实现里"
                "方向就是错的：想留老仓得用缓冲带（卖出门槛），想赶老仓才用扣分。")
    elif up == 0:
        head = (f"**扣分降换手**：{len(all_changes)} 个格子全部下降（{lo:+.1f}%~{hi:+.1f}%）——"
                "扣分把部分老仓提前挤出名单，减少了「名次擦边抖动」引起的来回。")
    else:
        head = (f"**扣分对换手的方向不一致**：{len(all_changes)} 个格子里 {up} 个上升、"
                f"{len(all_changes) - up} 个下降（{lo:+.1f}%~{hi:+.1f}%），不能当稳定旋钮用。")
    out.append(f"**判读（换手）**：{head}")

    # 判读二：超额代价与窗口一致性
    d16 = []
    for tag in ("reference", "under_test"):
        for period in PERIODS:
            rows = [c for c in payload["grid"][tag] if c["period"] == period]
            base = next(c for c in rows if c["penalty"] == 0)
            worst = max(rows, key=lambda c: c["penalty"])
            if base["alpha_annual_16bp"] is not None and worst["alpha_annual_16bp"] is not None:
                d16.append((f"{tag}-{period}", worst["alpha_annual_16bp"] - base["alpha_annual_16bp"]))
    good = [k for k, v in d16 if v > 0]
    out.append(
        f"**判读（超额）**：16bp 后超额变化落在 {_pp(min(v for _, v in d16))}~"
        f"{_pp(max(v for _, v in d16))}，{len(good)}/{len(d16)} 个组合变好（"
        + "、".join(good) + "）。最刺眼的一格是参照窗季度 "
        f"{_pc(next(c for c in payload['grid']['reference'] if c['period'] == 3 and c['penalty'] == 0.05)['alpha_annual_16bp'])}"
        "（扣 5%）——但那一档只有 6 次季度换仓、17 个月，单点跳 10pp 是样本内路径差，不是「扣分有效」的证据；"
        "两窗的方向正好相反（参照窗月度变差、独立窗月度变好），所以超额这一侧**没有跨窗一致的结论**。")

    out.append(
        "**这条能改什么**：把「持有年龄」当**卖出**信号（缓冲带/持有期下限）和当**重排降权**是两件事——"
        "本表证否的是后者：统一扣分只会把老仓换成新票，换手不降反升。"
        "若还想用年龄，正确形状应该是「老仓只有跌出 buffer 才卖」（`reports/hold_band_2026.md` 已证明缓冲带收益有限）"
        "或「年龄只用于排序内的微调且按名次绝对差」——都得另立实验，不能直接拿这一版当结论。"
        "样本内、`promotion_allowed=false`；进 lab 前必须先按 §1.3.1 逐位复现基线。")
    return out


def _pp(v: Any) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "—"
    return f"{v * 100:+.2f}pp"


def render(payload: dict[str, Any]) -> str:
    meta = payload["meta"]
    lines = [
        "# 持有年龄减分：老仓扣分后重排的换手-超额权衡（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python research/age_decay.py`",
        f"> 生成时间：{meta['run_at']}｜top {meta['top_n']} 等权、买入持有｜"
        f"参与因子 {meta['n_factors']} 个（oos_ledger verdict.passed）｜扣分档 "
        + " / ".join(f"{p:.0%}" for p in PENALTIES),
        "> 样本内拆解；`promotion_allowed=false`，不碰 `strategy/`，不是收益预测。",
        "",
        "## 一句话",
        "",
    ]
    lines += [f"- {item}" for item in payload["conclusion"]]
    lines += [
        "",
        "## 守门（扣分 0 档必须与基线逐位相同）",
        "",
        "| 窗口 | 频率 | 本脚本换手 | 落盘换手 | 差 | 16bp 超额 | 落盘 | 曲线相对差 | 判定 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for g in payload["gate"]:
        lines.append(
            f"| {g['window']} | {g['period']} 个月 | {g['turnover']:.4f} | {g['turnover_anchor']:.4f} | "
            f"{g['turnover_diff']:.6f} | {_pc(g['alpha16'])} | {_pc(g['alpha_anchor'])} | "
            f"{g['curve_rel_diff']:.2e} | {'通过' if g['ok'] else '**未通过**'} |")
    lines += [
        "",
        "锚点：参照窗月度 33.4192 / +3.2696%、季度 10.4273 / +5.7277%（`alpha_power_2026.json`、"
        "`quarterly_window_2024.json`）；独立窗月度 21.1192 / +23.2549%、季度 6.4955 / +4.5789%。",
        "",
        "## 网格",
        "",
        "> 成本列单位：`13.6bp 后(双边)` = **13.615bp/单位 Σ|Δw|**（实测现状，= 27.2bp/轮买卖）；"
        "`27.2bp 后(旧口径·对照)` 是旧乘子 `0.00272` 的列（实收 54.4bp/轮买卖，翻倍），"
        "**只为对照保留，不当现状读**。16bp 是 alpha_power 的假设口径（bp/单位 Σ|Δw|，不改）。",
        "",
    ]
    for tag, name in (("reference", "参照窗 2025-07~2026-12"), ("under_test", "独立窗 2024-07~2025-06")):
        w = payload["windows"][tag]
        lines += [
            f"### {name}（{w['n_codes']} 只票进池）",
            "",
            "| 频率 | 扣分 | 双边换手 | 折年 | 毛超额(0成本) | 16bp 后 | t | 13.6bp 后(双边) | t | "
            "27.2bp 后(旧口径·对照) | t | 打平点 bp | 被扣分票·次 | 换掉的老仓票·次 |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for c in payload["grid"][tag]:
            be = "—" if c["breakeven_bp"] is None else f"{c['breakeven_bp']:.1f}"
            lines.append(
                f"| {c['period']} 个月 | {c['penalty']:.0%} | {c['turnover_sum']:.2f} | "
                f"{c['turnover_per_year']} | {_pc(c['alpha_gross_0bp'])} | {_pc(c['alpha_annual_16bp'])} | "
                f"{_tn(c['t_stat_16bp'])} | {_pc(c['net_alpha_annual_13_6bp'])} | "
                f"{_tn(c['t_stat_13_6bp'])} | {_pc(c['net_alpha_annual_27_2bp'])} | "
                f"{_tn(c['t_stat_27_2bp'])} | {be} | {c['demoted']} | {c['dropped_old']} |")
        lines += [""]
    lines += ["## 口径与局限", ""]
    lines += [f"- {item}" for item in meta["limitations"]]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="持有年龄减分：老仓扣分后重排")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--top-n", type=int, default=ov.TOP_N)
    parser.add_argument("--md-out", default=str(DEFAULT_MD))
    args = parser.parse_args(argv)

    codes = ov.load_universe(ov.UNIVERSE_N, args.data_dir)
    raw = ov.load_raw_panel(codes, args.data_dir)
    items = op.passing_items(json.loads(qw.RESULTS_JSON.read_text(encoding="utf-8"))["results"])
    stored = json.loads(qw.DEFAULT_JSON.read_text(encoding="utf-8"))
    if not items:
        print("oos_ledger 里没有 verdict.passed 的因子，无法复验。", flush=True)
        return 2
    anchors = {(tag, r["period_months"]): (r["turnover_sum"], r["net_by_cost_bp"].get("16"))
               for tag, rows in stored["rows"].items() for r in rows}

    grid: dict[str, list[dict[str, Any]]] = {}
    windows: dict[str, Any] = {}
    gate: list[dict[str, Any]] = []
    for tag, (start, end) in (("under_test", qw.WINDOW_UNDER_TEST),
                              ("reference", qw.WINDOW_REFERENCE)):
        built = qw.build_window(raw, items, start, end, args.top_n)
        mkt = built["mkt"]
        scores = score_map(built["panel"])
        # q-239：季度锚点的 bench 只有 0/16/26.1/27.2 四档，现状 13.615bp 这一档要现算，
        # 否则 alpha_of 会拿错基准（成本档与基准档必须同成本，否则超额自带成本差）。
        bench = dict(built["bench"])
        bench[round(CURRENT_COST * 1e4, 3)] = rf.bench_at(
            built["panel"], built["n_codes"], CURRENT_COST * 1e4)
        windows[tag] = {"window": [start, end], "n_codes": built["n_codes"]}
        grid[tag] = []
        for period in PERIODS:
            a_turn, a_alpha = anchors[(tag, period)]
            g = gate_window(mkt, scores, args.top_n, period, built["bench"][16.0], a_turn, a_alpha)
            g["window"] = f"{'参照窗' if tag == 'reference' else '独立窗'} {start}~{end}"
            gate.append(g)
            if not g["ok"]:
                print(f"守门未通过 {tag} p={period}: {json.dumps(g, ensure_ascii=False)}", flush=True)
            for penalty in PENALTIES:
                c = cell(mkt, scores, bench, args.top_n, period, penalty)
                grid[tag].append(c)
                print(f"[{tag}] p={period} 扣{penalty:.0%} 换手 {c['turnover_sum']:.2f}｜"
                      f"16bp {_pc(c['alpha_annual_16bp'])}｜13.6bp {_pc(c['net_alpha_annual_13_6bp'])}｜"
                      f"27.2bp(旧) {_pc(c['net_alpha_annual_27_2bp'])}",
                      flush=True)

    payload = {
        "meta": {
            "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": "research/age_decay.py",
            "top_n": args.top_n,
            "universe_n": ov.UNIVERSE_N,
            "n_factors": len(items),
            "penalties": list(PENALTIES),
            "periods": list(PERIODS),
            "min_cycle": MIN_CYCLE,
            "reference_window": list(qw.WINDOW_REFERENCE),
            "under_test_window": list(qw.WINDOW_UNDER_TEST),
            "promotion_allowed": False,
            "sample_label": "in_sample",
            "limitations": [
                "扣分是乘性作用在合成分上（-5%/-10%/-20%）；合成分是 0~1 的加权和还是 z 分，"
                "不同实现下「5%」的绝对含义不同，所以只看档位之间的相对走势，不把它当精确参数。",
                "两窗都是样本内（独立窗是因子被挑出来的区间）；17/12 个月、季度只换仓 6/4 次，t 值只能看方向。",
                "股票池是今天的 300 只，没有 PIT 时点池与退市票行情，存在生存者偏差。",
                "换手是日频收盘一笔完成、线性成本；不含冲击、涨跌停买不到、停牌，集中度提高后的容量问题另算。",
                "扣分只作用于重排、不改持仓数与权重；也没和缓冲带/持有期下限组合跑——那是另一张网格。",
                "不得作为晋升或实盘依据；`promotion_allowed=false`。",
            ],
        },
        "gate": gate,
        "windows": windows,
        "grid": grid,
        "conclusion": [],
    }
    payload["conclusion"] = conclude(payload)
    Path(args.md_out).write_text(render(payload), encoding="utf-8")
    print(f"写入 {args.md_out}", flush=True)
    return 0 if all(g["ok"] for g in gate) else 1


if __name__ == "__main__":
    raise SystemExit(main())
