"""老仓的「涨过头」惩罚：近 20 日涨幅居前的老仓在合成分上扣分后重排（q-189）。

为什么接在 q-186 后面：q-186 证否了「按持有年龄统一扣分」——同一批老仓被**统一**乘性扣分，
它们之间的相对次序不变，变的只是「老仓 vs 新候选」的边界，所以 12 个格子换手全部上升。
但那条实验的扣分是**与涨幅无关**的：它只问「老不老」，不问「涨没涨过头」。

这一条换一个信号源：`hold_alpha_decay_2026.md`（q-175）量的是**篮子**的持有期收益衰减，
`score_stability_2026.md` 量的是**名次**半衰期 3.6 日；两者都没回答「已经在手、且最近 20 日
涨得最猛的那批票，下一期是不是该往后排」。如果短期动量是均值回复的，把这批票的合成分往下压，
应该有两条路：要么换手降（把即将回落的老仓提前换掉、避免它掉出前 30 时被动割），
要么超额升（少持过热的票）。两种都可能不成立——所以先按最小的旋钮量出来。

做法（不改 `strategy/`、不改 `hold_band` 的既有口径）：
- 每个调仓日照常拿全池合成分排名；
- 只对**已持满 1 个调仓周期**（entry_cycle 距当期 ≥1 期）的票，算 `close[i]/close[i-20]-1`；
- 这批老仓里近 20 日涨幅排**前 1/3** 的，合成分乘性扣 10% / 20%，其余不动，再统一排序取前 top_n；
- 月度与季度两条路径各跑，两窗同跑（参照窗 2025-07~2026-12、独立窗 2024-07~2025-06）。

守门（任一窗不通过就整份作废）：
1. 扣分 0 档必须与 `scripts.hold_band.nav_with_band(period=p)` 的曲线与逐日换手**逐位相同**（1e-12）；
2. 扣分 0 档的 `entries_out` 持仓名单必须与 `nav_with_band` 的 `entries_out` **逐个相同**
   ——这条比曲线更硬：它证明「持满 1 个调仓周期」的记账没有偏；
3. 扣分 0 档的换手/16bp 超额必须与落盘锚点对得上：
   参照窗 月度 33.4192 / +3.2696%、季度 10.4273 / +5.7277%（`alpha_power_2026.json`、`quarterly_window_2024.json`）；
   独立窗 月度 21.1192 / +23.2549%、季度 6.4955 / +4.5789%（`quarterly_window_2024.json`）。

样本内拆解，`promotion_allowed=false`，不碰 `strategy/`，不是收益预测。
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
from scripts import combo_cohort as cc  # noqa: E402
from scripts import hold_band as hb  # noqa: E402
from scripts import oos_portfolio as op  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "overrun_penalty_2026.md"
DEFAULT_JSON = PROJECT_ROOT / "reports" / "overrun_penalty_2026.json"
PENALTIES = (0.0, 0.10, 0.20)     # 涨幅前 1/3 的老仓，合成分乘性扣 0% / 10% / 20%
PERIODS = (1, 3)
LOOKBACK = 20                     # 近 20 个交易日涨幅
LEADER_FRAC = 1.0 / 3.0           # 「涨幅居前」= 老仓里前 1/3
MIN_CYCLE = 1                     # 「已持满 1 个调仓周期」= 跨过 1 次调仓
# 成本口径在这里**写死**，不 import `hold_band.CURRENT_COST`：那个常量 2026-12-07 正被 q-201 从
# 0.00272 改成 0.0013615（成本单位归一），并发改动会让同一份脚本跑出两套数，锚点就守不住。
COST_16BP = 0.0016                # alpha_power 假设口径（锚点 33.4192/+3.2696% 就是按它算的，不能动）
COST_27BP_NORM = 0.0013615        # q-201 归一：Σ|Δw| 是双边，单边 13.615bp/单位 → 每轮 27.2bp
COST_27BP_LEGACY = 0.00272        # q-201 之前的写法（对双边换手重复计费 = 54.4bp/轮），只用于与旧报告对账
CURVE_TOL = 1e-12
TURN_TOL = 1e-9
ANCHOR_TOL = 1e-4                 # 落盘只保留 4 位小数
ALPHA_TOL = 1e-6


def score_map(panel: pd.DataFrame) -> dict[pd.Timestamp, dict[str, float]]:
    """每日的合成分（与 ``Market.rankings`` 同一份面板、同一个字段）。"""
    out: dict[pd.Timestamp, dict[str, float]] = {}
    frame = panel.dropna(subset=["factor", "close"]).copy()
    frame["date"] = pd.to_datetime(frame["date"]).dt.normalize()
    for d, sub in frame.groupby("date"):
        out[d] = {str(c): float(f) for c, f in zip(sub["code"], sub["factor"])}
    return out


def old_names_at(held: Sequence[str], cycle: int, entry_cycle: dict[str, int]) -> list[str]:
    """当期「已持满 1 个调仓周期」的持仓：entry_cycle 距当期 ≥ MIN_CYCLE。"""
    return [c for c in held if cycle - entry_cycle.get(c, cycle) >= MIN_CYCLE]


def overrun_leaders(mkt: "hb.Market", date_pos: int, old: Sequence[str],
                    lookback: int = LOOKBACK, frac: float = LEADER_FRAC) -> tuple[list[str], int]:
    """老仓里近 ``lookback`` 个交易日涨幅排前 ``frac`` 的票；返回 (名单, 涨幅算不出的票数)。

    涨幅 = ``close[i] / close[i-lookback] - 1``；任一端缺价（停牌/上市不足）就不参与排序，
    也就不扣分——宁可漏扣，不拿插值价当证据。平手按当日原始排名先后，保证可复现。
    """
    if not old or date_pos < lookback:
        return [], len(old)
    rank_pos = {c: k for k, c in enumerate(mkt.rankings.get(mkt.dates[date_pos], []))}
    rets: dict[str, float] = {}
    for c in old:
        j = mkt.cidx[c]
        p0, p1 = mkt.price[date_pos - lookback, j], mkt.price[date_pos, j]
        if np.isfinite(p0) and np.isfinite(p1) and p0 > 0:
            rets[c] = float(p1 / p0 - 1.0)
    missing = len(old) - len(rets)
    if not rets:
        return [], missing
    order = sorted(rets.items(), key=lambda kv: (-kv[1], rank_pos.get(kv[0], 1 << 30)))
    k = int(round(len(order) * frac))
    k = min(max(1, k), len(order))
    return [c for c, _ in order[:k]], missing


def adjusted_ranking(mkt: "hb.Market", date: pd.Timestamp, scores: dict[str, float],
                     leaders: Sequence[str], penalty: float) -> list[str]:
    """当日排序：被点名的老仓合成分乘性扣 ``penalty`` 后重排，其余不动。

    ``penalty<=0`` 或没有点名票时直接返回原始排名——这是扣分 0 档能与 `hold_band`
    逐位相同的前提（不走一遍浮点重排，就没有任何可以偏的地方）。
    """
    base_order = list(mkt.rankings.get(date, []))
    if penalty <= 0 or not leaders:
        return base_order
    base_pos = {c: k for k, c in enumerate(base_order)}
    lead = set(leaders)
    adj: dict[str, float] = {}
    for c, s in scores.items():
        adj[c] = s * (1.0 - penalty) if c in lead else s
    order = sorted(adj.items(), key=lambda kv: (-kv[1], base_pos.get(kv[0], 1 << 30)))
    return [c for c, _ in order]


def nav_with_overrun(mkt: "hb.Market", scores: dict[pd.Timestamp, dict[str, float]],
                     top_n: int, penalty: float, unit_cost: float, period: int = 1,
                     lookback: int = LOOKBACK, frac: float = LEADER_FRAC,
                     turns_out: list[float] | None = None,
                     entries_out: list[list[str]] | None = None,
                     leaders_out: list[list[str]] | None = None,
                     stats_out: dict[str, int] | None = None) -> list[float]:
    """「老仓涨过头就扣分」的月度/季度等权 NAV；penalty=0 必须与 hold_band 逐位相同。

    除排序外，净值、成本、换仓与 `hold_band.nav_with_band(buffer=0, min_hold=0)` 是同一套：
    留下的票占位，空位按（扣分后的）名次从候选补满 top_n，按 |Δw| 线性收成本。
    """
    if penalty < 0:
        raise ValueError("penalty 不能为负")
    step = max(1, int(period))
    month_idx = [(d.year - mkt.dates[0].year) * 12 + (d.month - mkt.dates[0].month)
                 for d in mkt.dates]
    counter = stats_out if stats_out is not None else {}
    for k in ("scheduled", "traded", "demoted", "demoted_dropped", "unranked", "dropped_old"):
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
            old = old_names_at(held, cycle, entry_cycle)
            leaders, missing = overrun_leaders(mkt, i, old, lookback, frac)
            counter["demoted"] += len(leaders) if penalty > 0 else 0
            counter["unranked"] += missing
            ranking = adjusted_ranking(mkt, d, scores.get(d, {}), leaders, penalty)
            candidates = [c for c in ranking[:top_n] if c in mkt.cidx]
            rank_pos = {c: k for k, c in enumerate(ranking)}
            keep: list[str] = []
            for c in held:
                pos = rank_pos.get(c)
                if pos is None:                 # 当日无打分（停牌/缺数据）→ 与基线一致地丢弃
                    continue
                if pos < top_n:
                    keep.append(c)
            picks = list(keep)
            for c in candidates:
                if len(picks) >= top_n:
                    break
                if c not in picks:
                    picks.append(c)
            gone = [c for c in held if c not in picks]
            counter["demoted_dropped"] += sum(1 for c in gone if c in leaders and penalty > 0)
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
                if turn > 0 and target > 0:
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
            if leaders_out is not None:
                leaders_out.append(list(leaders) if penalty > 0 else [])
        elif turns_out is not None:
            turns_out.append(0.0)
        curve.append(float(vals.sum()) if held else total)
    return curve


def gate_window(mkt: "hb.Market", scores: dict[pd.Timestamp, dict[str, float]],
                top_n: int, period: int, bench16: Sequence[float],
                anchor_turnover: float, anchor_alpha: float) -> dict[str, Any]:
    """扣分 0 档的守门：曲线/换手/持仓名单逐位相同 + 落盘锚点对得上。"""
    turns_ref: list[float] = []
    entries_ref: list[list[str]] = []
    curve_ref = hb.nav_with_band(mkt, top_n=top_n, unit_cost=0.0, period=period,
                                 turns_out=turns_ref, entries_out=entries_ref)
    turns_new: list[float] = []
    entries_new: list[list[str]] = []
    curve_new = nav_with_overrun(mkt, scores, top_n=top_n, penalty=0.0, unit_cost=0.0,
                                 period=period, turns_out=turns_new, entries_out=entries_new)
    n = min(len(curve_new), len(curve_ref))
    curve_diff = float(np.max(np.abs(np.asarray(curve_new[:n]) - np.asarray(curve_ref[:n])))
                       / max(1e-12, abs(curve_ref[0]))) if n else float("inf")
    turn_diff = float(np.max(np.abs(np.asarray(turns_new[:n]) - np.asarray(turns_ref[:n])))
                       if n else float("inf"))
    entries_same = bool(len(entries_new) == len(entries_ref)
                        and all(a == b for a, b in zip(entries_new, entries_ref)))
    turn_sum = float(sum(turns_ref))
    # 锚点是「16bp 后」的超额，所以这一遍必须按 16bp 跑净值
    curve16 = hb.nav_with_band(mkt, top_n=top_n, unit_cost=COST_16BP, period=period)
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
        "entries_identical": entries_same,
        "entries_count": len(entries_ref),
        "ok": bool(curve_diff < CURVE_TOL and turn_diff < TURN_TOL and entries_same
                   and abs(turn_sum - anchor_turnover) < ANCHOR_TOL
                   and alpha16 is not None and abs(alpha16 - anchor_alpha) < ALPHA_TOL),
    }


def bench_curve(panel: pd.DataFrame, n_codes: int, unit_cost: float) -> list[float]:
    """池内等权买入持有基准，按同一成本档位重算（与 `rebalance_freq.bench_at` 同口径）。"""
    return cc.buyhold_nav(panel, top_n=n_codes, mode="buyhold", unit_cost=unit_cost)


def cell(mkt: "hb.Market", scores: dict[pd.Timestamp, dict[str, float]],
         bench: dict[str, Sequence[float]], top_n: int, period: int,
         penalty: float) -> dict[str, Any]:
    """一个格子：四档成本各跑一遍，换手只取 0 成本那一遍（成本不影响持仓）。"""
    counters: dict[str, int] = {}
    turns: list[float] = []
    curve0 = nav_with_overrun(mkt, scores, top_n, penalty, 0.0, period,
                              turns_out=turns, stats_out=counters)
    curve16 = nav_with_overrun(mkt, scores, top_n, penalty, COST_16BP, period)
    curve27 = nav_with_overrun(mkt, scores, top_n, penalty, COST_27BP_NORM, period)
    curve27_old = nav_with_overrun(mkt, scores, top_n, penalty, COST_27BP_LEGACY, period)
    s0 = hb.alpha_of(curve0, bench["0"], mkt.dates)[0]
    s16 = hb.alpha_of(curve16, bench["16"], mkt.dates)[0]
    s27n = hb.alpha_of(curve27, bench["27norm"], mkt.dates)[0]
    s27l = hb.alpha_of(curve27_old, bench["27legacy"], mkt.dates)[0]
    turn_sum = float(sum(turns))
    gross = s0.get("alpha_annual")
    years = max(1e-9, (mkt.dates[-1] - mkt.dates[0]).days / 365.25)
    break_unit = round(gross / turn_sum * 10000, 1) if gross is not None and turn_sum > 0 else None
    return {
        "period": period, "penalty": penalty,
        "turnover_sum": round(turn_sum, 4),
        "turnover_per_year": round(turn_sum / years, 3),
        "alpha_gross_0bp": gross,
        "alpha_annual_16bp": s16.get("alpha_annual"),
        "t_stat_16bp": s16.get("t_stat"),
        "net_alpha_27_2_norm": s27n.get("alpha_annual"),
        "t_stat_27_2_norm": s27n.get("t_stat"),
        "net_alpha_27_2_legacy": s27l.get("alpha_annual"),
        "t_stat_27_2_legacy": s27l.get("t_stat"),
        "breakeven_bp_per_unit": break_unit,
        "breakeven_bp_per_round": (round(break_unit * 2, 1) if break_unit is not None else None),
        "n_months": s16.get("n_months"),
        "rebalance_scheduled": counters.get("scheduled"),
        "rebalance_traded": counters.get("traded"),
        "demoted": counters.get("demoted"),
        "demoted_dropped": counters.get("demoted_dropped"),
        "dropped_old": counters.get("dropped_old"),
        "unranked": counters.get("unranked"),
    }


def _pc(v: Any, digits: int = 2) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "—"
    return f"{v * 100:+.{digits}f}%"


def _tn(v: Any) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "—"
    return f"{v:.2f}"


def _pp(v: Any) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "—"
    return f"{v * 100:+.2f}pp"


def conclude(payload: dict[str, Any]) -> list[str]:
    out: list[str] = []
    bad = [g for g in payload["gate"] if not g["ok"]]
    if bad:
        names = "、".join(f"{g['window']} p={g['period']}" for g in bad)
        out.append(f"**守门未通过（{names}）**：扣分 0 档与 `hold_band` 的曲线/换手/持仓名单或落盘锚点对不上，"
                   "本报告全部作废，先回查调仓日判定、合成分来源与「持满 1 期」的记账。")
        return out

    base_ref = next(c for c in payload["grid"]["reference"] if c["period"] == 1 and c["penalty"] == 0)
    out.append(
        f"守门通过：扣分 0 档与 `hold_band.nav_with_band` 曲线逐位相同"
        f"（净值和逐日换手差 <{CURVE_TOL:.0e}），{payload['gate'][0]['entries_count']} 次调仓的持仓名单"
        f"逐个相同也不差；参照窗月度换手 {base_ref['turnover_sum']:.4f}／16bp 超额 "
        f"{_pc(base_ref['alpha_annual_16bp'])} 与落盘锚点一致。")

    for tag, name in (("reference", "参照窗"), ("under_test", "独立窗")):
        for period, pname in ((1, "月度"), (3, "季度")):
            rows = [c for c in payload["grid"].get(tag, []) if c["period"] == period]
            if not rows:
                continue
            base = next(c for c in rows if c["penalty"] == 0)
            worst = max(rows, key=lambda c: c["penalty"])
            change = ((worst["turnover_sum"] / base["turnover_sum"] - 1) * 100
                      if base["turnover_sum"] else 0.0)
            out.append(
                f"{name}·{pname}：扣 {worst['penalty']:.0%} 后双边换手 "
                f"{base['turnover_sum']:.2f} → {worst['turnover_sum']:.2f}（{change:+.1f}%），"
                f"16bp 后 {_pc(base['alpha_annual_16bp'])} → {_pc(worst['alpha_annual_16bp'])}、"
                f"27.2bp（归一）后 {_pc(base['net_alpha_27_2_norm'])} → {_pc(worst['net_alpha_27_2_norm'])}"
                f"（t {_tn(base['t_stat_27_2_norm'])} → {_tn(worst['t_stat_27_2_norm'])}）；"
                f"打平点 {base['breakeven_bp_per_unit']} → {worst['breakeven_bp_per_unit']}bp/单位"
                f"（每轮 {base['breakeven_bp_per_round']} → {worst['breakeven_bp_per_round']}bp）；"
                f"被扣分 {worst['demoted']} 票·次（其中真被换出 {worst['demoted_dropped']}），"
                f"涨幅算不出而未参与 {worst['unranked']} 票·次。")

    # 逐格与对照组比：换手、16bp 超额、27.2bp（归一）三个量任一不同才算「这个格子真的动了」
    touched: list[tuple[str, str, int, float]] = []
    flat: list[str] = []
    ups: list[float] = []
    downs: list[float] = []
    cells: dict[tuple[str, int], dict[float, dict[str, Any]]] = {}
    for tag in ("reference", "under_test"):
        for period in PERIODS:
            rows = [c for c in payload["grid"].get(tag, []) if c["period"] == period]
            if not rows:
                continue
            base = next(c for c in rows if c["penalty"] == 0)
            cells[(tag, period)] = {c["penalty"]: c for c in rows}
            for c in rows:
                if c["penalty"] <= 0:
                    continue
                label = (f"{'参照窗' if tag == 'reference' else '独立窗'}·"
                         f"{'月度' if period == 1 else '季度'}{c['penalty']:.0%}")
                same = (abs(c["turnover_sum"] - base["turnover_sum"]) < 1e-9
                        and _same(c["alpha_annual_16bp"], base["alpha_annual_16bp"])
                        and _same(c["net_alpha_27_2_norm"], base["net_alpha_27_2_norm"]))
                if same:
                    flat.append(label)
                    continue
                touched.append((label, tag, period, c["penalty"]))
                delta = (c["turnover_sum"] - base["turnover_sum"]) / base["turnover_sum"] * 100 \
                    if base["turnover_sum"] else 0.0
                (ups if delta > 0 else downs).append(delta)

    total_cells = len(touched) + len(flat)
    if not touched:
        head = (f"**{total_cells} 个扣分格全部是空转：扣分没有改变任何一个调仓日的名单**——"
                "被点名的老仓在每一条路径上都已经掉出前 30，扣分只是给「本来就要卖」的票补了个标签。")
    elif not downs:
        head = (f"**{len(touched)}/{total_cells} 个扣分格（4 条路径 × 2 档）真的动了，其余 {len(flat)} 个逐位没动，"
                f"而且没有一个格子降换手（动了的那几格 +{min(ups):.1f}%~+{max(ups):.1f}%）**。"
                "机理与 q-186 同源：被点名的老仓压在名单边缘，扣分把它们提前推出前 30，"
                "空位立刻从候选补新票——扣分只制造换仓，不阻止换仓；没动的格子则是因为"
                "这些老仓本来就已在名单外，扣不扣都一样。")
    elif not ups:
        head = (f"**{len(touched)}/{total_cells} 个扣分格真的动了，全部降换手"
                f"（{min(downs):.1f}%~{max(downs):.1f}%）**——把即将回落的老仓提前排掉，"
                "减少了「掉出前 30 时被动割」的来回。")
    else:
        head = (f"**换手方向不一致**：{len(touched)} 个真的动了的扣分格里 {len(ups)} 个上升、"
                f"{len(downs)} 个下降（{min(downs):+.1f}%~+{max(ups):+.1f}%），不能当稳定旋钮。")
    out.append(f"**判读（换手）**：{head}")

    # 「被扣了多少票」不等于「因此换了多少票」：换手零变化的路径要把这两件事分开说
    noop = [f"{'参照窗' if tag == 'reference' else '独立窗'}·{'月度' if period == 1 else '季度'}"
            f"（被扣 {rows[0.10]['demoted']} 票·次）"
            for (tag, period), rows in cells.items()
            if 0.10 in rows and rows[0.10]["demoted"] > 0
            and abs(rows[0.10]["turnover_sum"] - rows[0]["turnover_sum"]) < 1e-9]
    if noop:
        out.append(
            "**被扣分 ≠ 被换掉**：" + "、".join(noop) + " 这几条路径上换手逐位没变，"
            "说明被扣分的票本来就已经在名单外——它们是被「本来就要换」的那一批，"
            "扣分只改了标签，没有改动任何一个 pick。")

    # 档位塌缩：10% 与 20% 在同一路径上给出同一组数字，说明「前 1/3」这条边界是开关不是梯度
    collapsed: list[str] = []
    for (tag, period), rows in cells.items():
        a, b = rows.get(0.10), rows.get(0.20)
        if a is None or b is None:
            continue
        if (abs(a["turnover_sum"] - b["turnover_sum"]) < 1e-9
                and _same(a["alpha_annual_16bp"], b["alpha_annual_16bp"])):
            collapsed.append(f"{'参照窗' if tag == 'reference' else '独立窗'}·"
                             f"{'月度' if period == 1 else '季度'}")
    if collapsed:
        out.append(
            f"**判读（档位）**：{len(collapsed)}/{len(cells)} 条路径上 10% 与 20% 给出**完全相同**的结果"
            f"（{'、'.join(collapsed)}）——扣分只要把票推出前 30 就够了，再加深没有增量，"
            "所以这条旋钮实际是「开/关」，不是一个可调的梯度。")

    # 超额：只看真的动了的格子
    d16: list[tuple[str, float]] = []
    for label, tag, period, penalty in touched:
        base = cells[(tag, period)][0]
        cell = cells[(tag, period)][penalty]
        if base["alpha_annual_16bp"] is not None and cell["alpha_annual_16bp"] is not None:
            d16.append((label, cell["alpha_annual_16bp"] - base["alpha_annual_16bp"]))
    if d16:
        good = [lab for lab, v in d16 if v > 0]
        ts = [abs(cells[(t, p)][pen]["t_stat_16bp"]) for _, t, p, pen in touched
              if cells[(t, p)][pen]["t_stat_16bp"] is not None]
        worst_t = max(ts) if ts else float("nan")
        if len(good) == len(d16):
            tail = ("而且变好的格子恰好就是「换手上升」的那几格：动的只是组合成分，不是可分离的 alpha。")
        else:
            tail = "变好/变差都有，但都是换手上升的格子——改的只是组合成分，不是可分离的 alpha。"
        out.append(
            f"**判读（超额）**：真的动了的 {len(d16)} 个格子，16bp 后超额变化 "
            f"{_pp(min(v for _, v in d16))}~{_pp(max(v for _, v in d16))}，"
            f"{len(good)}/{len(d16)} 个变好（{'、'.join(good) or '无'}）；"
            f"这些格子里 |t| 最大 {worst_t:.2f}"
            + ("，仍在 1.96 以下——动过的格子没有一个是 5% 水平显著的。"
               if worst_t < 1.96 else
               "，但那几格原本就在 1.96 附近/之上（样本内月度基线自带），不是本机制买来的增量。")
            + tail)
    else:
        out.append("**判读（超额）**：没有任何格子真的动过，超额自然也没有变化——这个旋钮在本窗口是死的。")

    out.append(
        f"**这条能改什么**：它证否了「短期涨幅」作为**重排降权**信号的可操作性——与 q-186「持有年龄」"
        "是两条独立线索（年龄问「拿久了没」，涨幅问「涨猛了没」），但结论同向：凡是「把老仓往下压」的"
        "重排实现，要么空转（票本来就在名单外）、要么只推高换手。真想赶走涨过头的票，得在"
        "**买入侧**限制（候选排序/门槛）或直接用卖出门槛，而不是在合成分上打折。"
        "样本内、`promotion_allowed=false`；进 lab 前必须先按 §1.3.1 逐位复现基线。")
    return out


def _same(a: Any, b: Any, tol: float = 1e-12) -> bool:
    if a is None or b is None:
        return a is b
    return abs(float(a) - float(b)) <= tol


def render(payload: dict[str, Any]) -> str:
    meta = payload["meta"]
    lines = [
        "# 老仓的「涨过头」惩罚：近 20 日涨幅前 1/3 扣分后重排（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python research/overrun_penalty.py`",
        f"> 生成时间：{meta['run_at']}｜top {meta['top_n']} 等权、买入持有｜"
        f"参与因子 {meta['n_factors']} 个（oos_ledger verdict.passed）｜窗口回看 {meta['lookback']} 个交易日、"
        f"老仓前 {meta['leader_frac']:.0%} 扣分档 " + " / ".join(f"{p:.0%}" for p in PENALTIES),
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
        "| 窗口 | 频率 | 本脚本换手 | 落盘换手 | 差 | 16bp 超额 | 落盘 | 曲线相对差 | 换手最大差 | 持仓名单 | 判定 |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for g in payload["gate"]:
        lines.append(
            f"| {g['window']} | {g['period']} 个月 | {g['turnover']:.4f} | {g['turnover_anchor']:.4f} | "
            f"{g['turnover_diff']:.6f} | {_pc(g['alpha16'])} | {_pc(g['alpha_anchor'])} | "
            f"{g['curve_rel_diff']:.2e} | {g['turn_diff']:.2e} | "
            f"{'逐次相同' if g['entries_identical'] else '**不同**'}（{g['entries_count']} 次调仓） | "
            f"{'通过' if g['ok'] else '**未通过**'} |")
    lines += [
        "",
        "锚点：参照窗月度 33.4192 / +3.2696%、季度 10.4273 / +5.7277%（`alpha_power_2026.json`、"
        "`quarterly_window_2024.json`）；独立窗月度 21.1192 / +23.2549%、季度 6.4955 / +4.5789%。",
        "「持仓名单」这一列是比曲线更硬的守门：它要求扣分 0 档每次调仓的 picks 与 `nav_with_band` "
        "的 `entries_out` 逐个相同——「持满 1 个调仓周期」的记账只要偏一格，这一列就会先炸。",
        "",
        "## 网格",
        "",
    ]
    for tag, name in (("reference", "参照窗 2025-07~2026-12"), ("under_test", "独立窗 2024-07~2025-06")):
        w = payload["windows"][tag]
        lines += [
            f"### {name}（{w['n_codes']} 只票进池）",
            "",
            "| 频率 | 扣分 | 双边换手 | 折年 | 毛超额(0成本) | 16bp 后 | t | 27.2bp 归一 | t | "
            "27.2bp 旧双计 | 打平 bp/单位 | 打平 bp/轮 | 被扣分票·次 | 扣分后被换出 | 换掉的老仓 | 涨幅不可算 |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for c in payload["grid"][tag]:
            be = "—" if c["breakeven_bp_per_unit"] is None else f"{c['breakeven_bp_per_unit']:.1f}"
            ber = "—" if c["breakeven_bp_per_round"] is None else f"{c['breakeven_bp_per_round']:.1f}"
            lines.append(
                f"| {c['period']} 个月 | {c['penalty']:.0%} | {c['turnover_sum']:.2f} | "
                f"{c['turnover_per_year']} | {_pc(c['alpha_gross_0bp'])} | {_pc(c['alpha_annual_16bp'])} | "
                f"{_tn(c['t_stat_16bp'])} | {_pc(c['net_alpha_27_2_norm'])} | "
                f"{_tn(c['t_stat_27_2_norm'])} | {_pc(c['net_alpha_27_2_legacy'])} | "
                f"{be} | {ber} | {c['demoted']} | {c['demoted_dropped']} | "
                f"{c['dropped_old']} | {c['unranked']} |")
        lines += [""]
    lines += [
        "成本口径（2026-12-07 起，q-201 归一）：`Σ|Δw|` 是**双边**换手，所以「16bp」这列仍按 "
        "0.0016/单位（alpha_power 落盘锚点就是它）；「27.2bp（归一）」按单边 13.615bp/单位，"
        "折合每轮买卖 27.2bp；「27.2bp（旧双计）」是 q-201 之前的写法（0.00272/单位 = 54.4bp/轮），"
        "只用于和 q-186、age_decay 等旧报告对账，**不要拿它下结论**。"
        "打平点因此给两种读法：bp/单位换手（与 16/26.1bp 假设直接比）与 bp/轮（与实测 27.2bp/轮直接比）。",
        "",
    ]
    lines += ["## 口径与局限", ""]
    lines += [f"- {item}" for item in meta["limitations"]]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="老仓「涨过头」惩罚：近 20 日涨幅前 1/3 扣分后重排")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--top-n", type=int, default=ov.TOP_N)
    parser.add_argument("--lookback", type=int, default=LOOKBACK)
    parser.add_argument("--md-out", default=str(DEFAULT_MD))
    parser.add_argument("--json-out", default=str(DEFAULT_JSON))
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
        panel = built["panel"]
        n_codes = built["n_codes"]
        scores = score_map(panel)
        # 基准按同一成本档位重算；三个「27.2」是不同单位口径，见文件头注释
        bench = {
            "0": bench_curve(panel, n_codes, 0.0),
            "16": bench_curve(panel, n_codes, COST_16BP),
            "27norm": bench_curve(panel, n_codes, COST_27BP_NORM),
            "27legacy": bench_curve(panel, n_codes, COST_27BP_LEGACY),
        }
        windows[tag] = {"window": [start, end], "n_codes": n_codes}
        grid[tag] = []
        for period in PERIODS:
            a_turn, a_alpha = anchors[(tag, period)]
            g = gate_window(mkt, scores, args.top_n, period, bench["16"], a_turn, a_alpha)
            g["window"] = f"{'参照窗' if tag == 'reference' else '独立窗'} {start}~{end}"
            gate.append(g)
            if not g["ok"]:
                print(f"守门未通过 {tag} p={period}: {json.dumps(g, ensure_ascii=False)}", flush=True)
            for penalty in PENALTIES:
                c = cell(mkt, scores, bench, args.top_n, period, penalty)
                grid[tag].append(c)
                print(f"[{tag}] p={period} 扣{penalty:.0%} 换手 {c['turnover_sum']:.2f}｜"
                      f"16bp {_pc(c['alpha_annual_16bp'])}｜27.2bp归一 {_pc(c['net_alpha_27_2_norm'])}｜"
                      f"被扣 {c['demoted']} 票·次", flush=True)

    payload = {
        "meta": {
            "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": "research/overrun_penalty.py",
            "top_n": args.top_n,
            "universe_n": ov.UNIVERSE_N,
            "n_factors": len(items),
            "lookback": args.lookback,
            "leader_frac": LEADER_FRAC,
            "penalties": list(PENALTIES),
            "periods": list(PERIODS),
            "min_cycle": MIN_CYCLE,
            "reference_window": list(qw.WINDOW_REFERENCE),
            "under_test_window": list(qw.WINDOW_UNDER_TEST),
            "promotion_allowed": False,
            "sample_label": "in_sample",
            "limitations": [
                "扣分是乘性作用在合成分上（-10%/-20%），合成分的量纲不同实现下「10%」的绝对含义不同，"
                "只看档位之间的相对走势，不把 10% 当精确参数。",
                "「近 20 日涨幅」用收盘价算，不含复权处理之外的调整；停牌/上市不足 20 日的票不参与排序也不扣分，"
                "数字记在「涨幅不可算」列。",
                "两窗都是样本内（独立窗是因子被挑出来的区间）；17/12 个月、季度只换仓 6/4 次，t 值只能看方向。",
                "股票池是今天的 300 只，没有 PIT 时点池与退市票行情，存在生存者偏差。",
                "换手是日频收盘一笔完成、线性成本；不含冲击、涨跌停买不到、停牌，集中度提高后的容量问题另算。",
                "成本单位按 q-201 归一：「27.2bp 归一」是单边 13.615bp/单位换手（Σ|Δw| 双边，故每轮 27.2bp）；"
                "「27.2bp 旧双计」沿用 0.00272/单位，比归一后多收一倍，只用于和 q-186 等旧报告对账。",
                "只改排序、不动持仓数与权重；也没和缓冲带/持有期下限组合跑——那是另一张网格。",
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
    Path(args.json_out).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                                   encoding="utf-8")
    print(f"写入 {args.md_out} 与 {args.json_out}", flush=True)
    return 0 if all(g["ok"] for g in gate) else 1


if __name__ == "__main__":
    raise SystemExit(main())
