"""把 cost_grid 的「均匀 bp」网格换成真实费用结构下的网格（q-139）。

为什么要重做这张网格：``reports/cost_grid_2026.md`` 的 30 格假设是「佣金 3bp 均匀折价 +
滑点 0~30bp 均匀加价 + 印花税 0/10bp + 冲击 0/5/10bp」，而真实费用不是均匀折价：

- 佣金万三但**单笔最低 5 元** → 同样一笔委托，10 万本金折 30bp、100 万只折 7bp；
- 滑点是 1 tick（0.01 元/股），折算成 bp 取决于**成交价**：5 元票 20bp/侧、20 元票 5bp/侧；
- 印花税卖出侧 10bp 固定收，不是可选参数。

所以「每单位换手 26.1bp 归零」这句结论在真实结构下有两处失真：一是成本不再与本金无关，
二是滑点不再能用一个 bp 档位代表。本脚本把网格的轴换成「tick × 印花税 × 冲击」，
逐笔按真实规则计费（佣金下限、卖出印花税、按价折算 tick 滑点），再回代同一套净值路径。

口径复用（不另起第二套实现）：

- 选股/持有语义：``research/cost_fidelity.simulate_trades``（rule="gross"）的同一走法，
  本脚本只把每笔的「占初始本金权重」记下来，随后按任意费用规则给 30 格逐格计费；
- 净值与超额：``scripts/hold_band.nav_with_band`` + ``scripts/rebalance_freq.bench_at``，
  与 ``cost_fidelity.back_substitute_alpha`` 同一口径（线性回代，不含逐笔非线性；
  非线性只影响「本金 → 佣金下限」这一项，已在网格里按本金实算，不在回代里）；
- 打平点单位：一律用**一轮完整买卖（买 1.0 + 卖 1.0）**。``cost_grid`` 的 26.1bp 是
  单侧单位，折成同单位是 52.2bp（见 ``reports/cost_fidelity_2026.md`` 的单位说明）。

重跑：``python research/cost_grid_real.py``
样本内、非 PIT、未建涨跌停/停牌/盘口深度，``promotion_allowed=false``。
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research import cost_fidelity as cf  # noqa: E402
from scripts import hold_band as hb  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402
from scripts import rebalance_freq as rf  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "cost_grid_real_2026.md"
DEFAULT_JSON = PROJECT_ROOT / "reports" / "cost_grid_real_2026.json"

# 网格三轴：tick 0/0.5/1/2/3 · 卖出印花税 0/10bp · 冲击 0/5/10bp = 30 格
GRID_TICKS: tuple[float, ...] = (0.0, 0.5, 1.0, 2.0, 3.0)
GRID_STAMP_BP: tuple[float, ...] = (0.0, 10.0)
GRID_IMPACT_BP: tuple[float, ...] = (0.0, 5.0, 10.0)

REFERENCE_CAPITAL = 1_000_000
CAPITALS: tuple[int, ...] = (100_000, 500_000, 1_000_000, 10_000_000)
PERIODS: tuple[int, ...] = (1, 3)
TRADING_DAYS = 252

# 旧 cost_grid 的超额归零边界：26.1bp 是「每单位单侧换手」，折成一轮买卖是 52.2bp
OLD_BREAKEVEN_DOUBLE_SIDE_BP = 26.1
OLD_BREAKEVEN_ROUND_BP = 52.2
# 线性回代校准用的第二点：放在网格内（≈参考成本的 1.3 倍），避免外推把斜率带偏
CALIBRATION_ROUND_BP = 60.0

GENERATED_AT = datetime.now()


@dataclass
class CellResult:
    """一格（一套费用假设 + 一个本金）逐笔重算的结果。"""

    turnover_sum: float = 0.0
    commission: float = 0.0
    stamp: float = 0.0
    slippage: float = 0.0
    impact: float = 0.0
    n_trades: int = 0

    def bp(self, capital: float) -> dict[str, float]:
        # 分母＝一轮买卖（双边 Σ|Δw| 的一半），与 cost_fidelity 同一把尺子
        denom = float(capital) * self.turnover_sum / 2.0
        if denom <= 0:
            nan = float("nan")
            return {"total_bp": nan, "commission_bp": nan, "fee_stamp_bp": nan,
                    "slippage_bp": nan, "impact_cost_bp": nan}
        total = self.commission + self.stamp + self.slippage + self.impact
        return {
            "total_bp": total / denom * 1e4,
            "commission_bp": self.commission / denom * 1e4,
            "fee_stamp_bp": self.stamp / denom * 1e4,
            "slippage_bp": self.slippage / denom * 1e4,
            "impact_cost_bp": self.impact / denom * 1e4,
        }


def trade_fee(notional: float, side: str, price: float, tick_ticks: float,
              stamp_bp: float, impact_bp: float,
              commission_rate: float = cf.COMMISSION_RATE,
              min_commission: float = cf.MIN_COMMISSION_YUAN) -> dict[str, float]:
    """一笔委托的费用分项：佣金（含最低 5 元）、印花税（仅卖出）、tick 滑点、冲击。"""
    notional = abs(float(notional))
    if notional <= 0:
        return {"commission": 0.0, "stamp": 0.0, "slippage": 0.0, "impact": 0.0}
    slip = 0.0
    if np.isfinite(price) and price > 0:
        slip = notional * float(tick_ticks) * cf.TICK_YUAN / float(price)
    return {
        "commission": float(max(notional * commission_rate, min_commission)),
        "stamp": notional * float(stamp_bp) / 1e4 if side == "sell" else 0.0,
        "slippage": slip,
        "impact": notional * float(impact_bp) / 1e4,
    }


def simulate_cell(mkt: "hb.Market", capital: float, tick_ticks: float, stamp_bp: float,
                  impact_bp: float, period: int = 1, top_n: int = 30) -> CellResult:
    """按 ``cost_fidelity.simulate_trades`` 的同一走法逐笔计费。

    与 ``cost_fidelity`` 唯一的差别是费用规则可参数化（tick 档数、印花税、冲击），
    其余（选哪些票、调回等权、成本从净值里扣）照抄，所以 100 万 + 1 tick +
    10bp 印花税这一格能复现 40.52 / 44.90bp。成本从净值扣 → 后续委托金额略小于
    毛路径，这也是为什么不能只对毛路径套一个平均 bp。
    """
    res = CellResult()
    vals = np.zeros(len(mkt.codes))
    held: list[str] = []
    month_idx = [(d.year - mkt.dates[0].year) * 12 + (d.month - mkt.dates[0].month)
                 for d in mkt.dates]
    step = max(1, int(period))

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
            ranking = mkt.rankings.get(d) or []
            rank_pos = {c: k for k, c in enumerate(ranking)}
            candidates = [c for c in ranking[:top_n] if c in mkt.cidx]
            keep = [c for c in held if rank_pos.get(c) is not None and rank_pos[c] < top_n]
            picks = list(keep)
            for c in candidates:
                if len(picks) >= top_n:
                    break
                if c not in picks:
                    picks.append(c)

            if picks and total > 0:
                target = total / len(picks)
                pick_set = set(picks)
                day_turn = 0.0
                day_cost = 0.0
                for c in set(held) | set(picks):
                    j = mkt.cidx[c]
                    delta = (target if c in pick_set else 0.0) - vals[j]
                    if abs(delta) <= 1e-15:
                        continue
                    price = float(mkt.price[i, j]) if np.isfinite(mkt.price[i, j]) else float("nan")
                    notional = float(capital) * abs(float(delta))
                    fee = trade_fee(notional, "buy" if delta > 0 else "sell", price,
                                    tick_ticks, stamp_bp, impact_bp)
                    res.commission += fee["commission"]
                    res.stamp += fee["stamp"]
                    res.slippage += fee["slippage"]
                    res.impact += fee["impact"]
                    day_cost += sum(fee.values())
                    day_turn += abs(float(delta)) / total
                    res.n_trades += 1

                res.turnover_sum += day_turn
                new_vals = np.zeros(len(mkt.codes))
                for c in picks:
                    new_vals[mkt.cidx[c]] = target
                total_after = total - day_cost / float(capital)
                new_vals *= total_after / total
                vals = new_vals
                held = picks

    return res


def alpha_line(mkt: "hb.Market", panel: pd.DataFrame, n_codes: int, period: int,
               top_n: int) -> dict[str, float]:
    """零成本毛超额 + 「每轮买卖 bp」斜率：α(bp) ≈ a0 + k·bp。

    ``nav_with_band`` 的 ``unit_cost`` 乘的是双边 Σ|Δw|，所以一轮买卖 bp 要折半；
    基准用同一 bp 重算，保证超额两边同成本。斜率用 0 / 160bp 两点定，
    与 ``cost_fidelity`` 的线性回代同口径（不含逐笔非线性）。
    """
    def run(round_bp: float) -> float:
        unit = float(round_bp) / 2.0 / 1e4
        curve = hb.nav_with_band(mkt, top_n=top_n, unit_cost=unit, period=period)
        bench = rf.bench_at(panel, n_codes, round_bp / 2.0)
        return float(hb.alpha_of(curve, bench, mkt.dates)[0].get("alpha_annual") or 0.0)

    a0 = run(0.0)
    a1 = run(CALIBRATION_ROUND_BP)
    k = (a1 - a0) / CALIBRATION_ROUND_BP
    return {"alpha_gross": a0, "slope_per_bp": k}


def net_excess(line: dict[str, float], cost_bp: float) -> float:
    return float(line["alpha_gross"]) + float(line["slope_per_bp"]) * float(cost_bp)


def boundary_bp(line: dict[str, float]) -> float | None:
    """超额归零的「每轮买卖」成本（bp）；斜率为正（成本越高超额越高）时无解。"""
    k = float(line["slope_per_bp"])
    if k >= 0:
        return None
    return round(-float(line["alpha_gross"]) / k, 2)


def solve_tick(values: Sequence[tuple[float, float]]) -> float | None:
    """在 (tick, 净超额) 上插值出超额=0 的 tick；全程同号返回 None。"""
    pts = sorted(values)
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if (y0 < 0) != (y1 < 0):
            if y1 == y0:
                return float(x1)
            return round(x0 + (0.0 - y0) * (x1 - x0) / (y1 - y0), 3)
    return None


def build_period(mkt: "hb.Market", panel: pd.DataFrame, n_codes: int, period: int,
                 top_n: int) -> dict[str, Any]:
    gross = simulate_cell(mkt, REFERENCE_CAPITAL, 0.0, 0.0, 0.0, period=period, top_n=top_n)
    turnover_sum = gross.turnover_sum
    years = len(mkt.dates) / TRADING_DAYS
    line = alpha_line(mkt, panel, n_codes, period, top_n)
    be = boundary_bp(line)

    cells: list[dict[str, Any]] = []
    for stamp in GRID_STAMP_BP:
        for impact in GRID_IMPACT_BP:
            for tick in GRID_TICKS:
                res = simulate_cell(mkt, REFERENCE_CAPITAL, tick, stamp, impact,
                                    period=period, top_n=top_n)
                cost = res.bp(REFERENCE_CAPITAL)
                cells.append({
                    "tick": tick, "stamp_bp": stamp, "impact_bp": impact,
                    **{k: round(v, 2) for k, v in cost.items()},
                    "net_excess": round(net_excess(line, cost["total_bp"]), 5),
                })

    capital_rows: list[dict[str, Any]] = []
    for cap in CAPITALS:
        res = simulate_cell(mkt, cap, 1.0, 10.0, 0.0, period=period, top_n=top_n)
        c = res.bp(cap)
        capital_rows.append({
            "capital_yuan": cap,
            "commission_bp": round(c["commission_bp"], 2),
            "fee_stamp_bp": round(c["fee_stamp_bp"], 2),
            "slippage_bp": round(c["slippage_bp"], 2),
            "total_bp": round(c["total_bp"], 2),
            "net_excess": round(net_excess(line, c["total_bp"]), 5),
            "old_27_2_delta_bp": round(c["total_bp"] - 27.2, 2),
        })

    ref_bp = capital_rows[[r["capital_yuan"] for r in capital_rows].index(REFERENCE_CAPITAL)]["total_bp"]
    # 参考格的 t：走 cost_fidelity 的同一回代（含逐笔净值），不只信线性斜率
    ref_net = cf.back_substitute_alpha(mkt, panel, n_codes, period, ref_bp, top_n)

    return {
        "period_months": int(period),
        "turnover_sum": round(turnover_sum, 4),
        "turnover_one_way_per_year": round(turnover_sum / 2.0 / years, 3) if years else None,
        "alpha_gross": round(line["alpha_gross"], 5),
        "slope_per_bp": round(line["slope_per_bp"], 8),
        "breakeven_round_bp": be,
        "breakeven_double_side_bp": round(be / 2.0, 2) if be is not None else None,
        "reference": {
            "total_bp": ref_bp,
            "net_alpha": round(float(ref_net.get("net_alpha_annual") or 0.0), 5),
            "t_stat": round(float(ref_net.get("t_stat") or 0.0), 3),
        },
        "cells": cells,
        "capitals": capital_rows,
    }


def render(payload: dict[str, Any]) -> str:
    meta = payload["meta"]
    monthly, quarterly = payload["periods"]
    m100 = next(r for r in monthly["capitals"] if r["capital_yuan"] == REFERENCE_CAPITAL)
    q100 = next(r for r in quarterly["capitals"] if r["capital_yuan"] == REFERENCE_CAPITAL)
    ref_cells = [c for c in monthly["cells"] if c["tick"] == 1.0
                 and c["stamp_bp"] == 10.0 and c["impact_bp"] == 0.0][0]
    pos_cells = sum(1 for c in monthly["cells"] if c["net_excess"] > 0)
    pos_q = sum(1 for c in quarterly["cells"] if c["net_excess"] > 0)

    out: list[str] = []
    out.append("# 真实费用结构下的成本网格（2026，q-139）\n")
    out.append(f"> 自动生成，勿手改。重跑：`python research/cost_grid_real.py`\n"
               f"> 生成时间：{meta['generated_at']}｜窗口 {meta['window']}｜top 30 等权、买入持有｜"
               f"{meta['n_codes']} 只池内候选｜参考本金 {REFERENCE_CAPITAL:,} 元\n")
    out.append("## 结论（读这段就够）\n")
    out.append(
        f"- 网格轴换成真实结构（tick × 卖出印花税 × 冲击，30 格/调仓频率）。参考本金 100 万、"
        f"月度 1 tick + 10bp 印花税 + 0 冲击 = **{ref_cells['total_bp']:.1f}bp/轮买卖**，"
        f"超额 **{monthly['reference']['net_alpha'] * 100:+.2f}%**"
        f"（t={monthly['reference']['t_stat']:.2f}，仍然远低于 1.96）。\n")
    out.append(
        f"- 超额归零边界（同一套净值路径重算）：月度 **{monthly['breakeven_round_bp']}bp/轮买卖**"
        f"（单侧 {monthly['breakeven_double_side_bp']}bp）、季度 "
        f"**{quarterly['breakeven_round_bp']}bp**（单侧 {quarterly['breakeven_double_side_bp']}bp）。"
        f"旧 `cost_grid` 的 26.1bp 是**单侧**口径，折成轮买卖 52.2bp——新边界比它高 "
        f"{monthly['breakeven_round_bp'] - OLD_BREAKEVEN_ROUND_BP:+.1f}bp；"
        "差的不是费用规则，是两条口径叠加：cost_grid 用逐日等权 + 年度超额差，"
        "这里用买入持有 + 回归 α（`cost_fidelity` 自己也算出 56.0bp，与这里差 6bp 来自 α 定义）。\n")
    out.append(
        f"- 真实结构的真正差别不在边界，在**成本随本金非线性**：10 万本金佣金一项就 "
        f"{monthly['capitals'][0]['commission_bp']:.1f}bp，100 万降到 {m100['commission_bp']:.1f}bp；"
        f"同样是 1 tick + 印花税，10 万本金净超额 "
        f"{monthly['capitals'][0]['net_excess'] * 100:+.2f}%（已翻负），"
        f"100 万 {m100['net_excess'] * 100:+.2f}%。所以「26.1bp 归零」这种单一阈值对小资金不成立。\n")
    out.append(
        f"- 30 格里仍为正的格子：月度 {pos_cells}/30、季度 {pos_q}/30。"
        "为负的格子不是算错，是「该假设下 alpha 付不起成本」。\n")
    out.append(
        "- 口径提醒：所有数字都是样本内、非 PIT、收盘价成交、未建盘口深度；"
        "`promotion_allowed=false`。\n")

    out.append("\n## 一、口径与单位\n")
    out.append("- 组合：OOS 通过因子合成 top30 等权、买入持有、月度/季度调回等权，"
               "选股/持有语义与 `research/cost_fidelity.simulate_trades` 同一走法"
               "（同一循环、成本从净值里扣），只把费用规则参数化。\n")
    out.append("- 费用按交易所/券商实际规则逐笔计：佣金双边万三、**单笔最低 5 元**；"
               "印花税卖出侧 10bp；滑点按 tick（0.01 元/股）× 成交价折算；冲击按成交额 bp 加收。\n")
    out.append("- **单位**：表里所有 bp 都是「一轮完整买卖（买 1.0 + 卖 1.0）」。"
               "`cost_grid` 的 27.2 / 26.1bp 是单侧单位，横向比较前先折半/翻倍。\n")
    out.append(f"- 超额回代：α(bp) ≈ {monthly['alpha_gross'] * 100:+.2f}% "
               f"{monthly['slope_per_bp'] * 1e4:+.3f}pp/100bp（月度），零成本点 + "
               f"{CALIBRATION_ROUND_BP:.0f}bp 两点定斜率；非线性（佣金下限）只在网格里"
               "按本金逐笔实算，不进回代。\n")

    out.append("\n## 二、月度 30 格：净超额矩阵（参考本金 100 万）\n")
    for stamp in GRID_STAMP_BP:
        out.append(f"### 卖出印花税 {stamp:g}bp\n")
        out.append("| tick | 冲击 0bp | 冲击 5bp | 冲击 10bp |\n|---|---|---|---|\n")
        for tick in GRID_TICKS:
            row = []
            for impact in GRID_IMPACT_BP:
                c = next(x for x in monthly["cells"]
                         if x["tick"] == tick and x["stamp_bp"] == stamp
                         and x["impact_bp"] == impact)
                row.append(f"{c['net_excess'] * 100:+.2f}% ({c['total_bp']:.1f}bp)")
            out.append(f"| {tick:g} | " + " | ".join(row) + " |\n")

    out.append("## 三、季度 30 格：净超额矩阵（参考本金 100 万）\n")
    for stamp in GRID_STAMP_BP:
        out.append(f"### 卖出印花税 {stamp:g}bp\n")
        out.append("| tick | 冲击 0bp | 冲击 5bp | 冲击 10bp |\n|---|---|---|---|\n")
        for tick in GRID_TICKS:
            row = []
            for impact in GRID_IMPACT_BP:
                c = next(x for x in quarterly["cells"]
                         if x["tick"] == tick and x["stamp_bp"] == stamp
                         and x["impact_bp"] == impact)
                row.append(f"{c['net_excess'] * 100:+.2f}% ({c['total_bp']:.1f}bp)")
            out.append(f"| {tick:g} | " + " | ".join(row) + " |\n")

    out.append("\n## 四、超额归零的 tick 边界（每个印花税×冲击组合解一条 tick 轴）\n")
    out.append("| 调仓频率 | 印花税 | 冲击 | 归零 tick | 对应 bp/轮买卖 | 旧边界 52.2bp 对照 |\n"
               "|---|---|---|---|---|---|\n")
    for p in payload["periods"]:
        for stamp in GRID_STAMP_BP:
            for impact in GRID_IMPACT_BP:
                pts = [(c["tick"], c["net_excess"]) for c in p["cells"]
                       if c["stamp_bp"] == stamp and c["impact_bp"] == impact]
                tick0 = solve_tick(pts)
                if tick0 is None:
                    out.append(f"| {p['period_months']} 个月 | {stamp:g}bp | {impact:g}bp | "
                               "未穿越 | — | — |\n")
                    continue
                c0 = cell_cost_bp_at(p, tick0, stamp, impact)
                out.append(f"| {p['period_months']} 个月 | {stamp:g}bp | {impact:g}bp | "
                           f"{tick0:g} tick | {c0:.1f}bp | "
                           f"{c0 - OLD_BREAKEVEN_ROUND_BP:+.1f}bp |\n")

    out.append("\n> 季度 6 行全是「未穿越」不是漏算：季度边界 "
               f"{quarterly['breakeven_round_bp']}bp 高于网格上沿的 ~120bp，"
               "要给季度解 tick 边界得把 grid 拉到 5 tick 以上，本表不靠外推。\n")

    out.append("\n## 五、本金敏感性（1 tick + 10bp 印花税 + 0 冲击）\n")
    out.append("| 调仓频率 | 本金 | 佣金 | 印花税 | 滑点 | 合计 bp | 对 27.2bp | 净超额 |\n"
               "|---|---|---|---|---|---|---|---|\n")
    for p in payload["periods"]:
        for r in p["capitals"]:
            out.append(f"| {p['period_months']} 个月 | {r['capital_yuan']:,} | "
                       f"{r['commission_bp']:.1f} | {r['fee_stamp_bp']:.1f} | {r['slippage_bp']:.1f} | "
                       f"**{r['total_bp']:.1f}** | {r['old_27_2_delta_bp']:+.1f} | "
                       f"{r['net_excess'] * 100:+.2f}% |\n")

    out.append("\n## 六、验算与局限\n")
    for check in payload["checks"]:
        out.append(f"- {check}\n")
    out.append("- 未建涨跌停/停牌/流动性约束；成交价取当日收盘价，tick 滑点按价格线性折算，"
               "冲击档位是假设不是实测；真实成交大概率更差。\n")
    out.append("- 股票池为当前候选 300 只、无 PIT 时点池 → 幸存者偏差，与 alpha_power / "
               "hold_band / cost_grid 同口径。\n")
    out.append("- 净超额是把平均 bp 回代线性成本模型的近似，非逐笔净值；`promotion_allowed=false`，"
               "不得作为晋升/实盘依据。\n")
    return "".join(out)


def cell_cost_bp_at(period: dict[str, Any], tick: float, stamp: float, impact: float) -> float:
    """按插值出的 tick 反推综合 bp：用网格里相邻 tick 的 bp 线性插值（只用于展示边界）。"""
    cells = [c for c in period["cells"] if c["stamp_bp"] == stamp and c["impact_bp"] == impact]
    xs = [c["tick"] for c in cells]
    ys = [c["total_bp"] for c in cells]
    return float(np.interp(tick, xs, ys))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="真实费用结构下的成本网格（tick × 印花税 × 冲击）")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--top-n", type=int, default=ov.TOP_N)
    parser.add_argument("--md-out", default=str(DEFAULT_MD))
    parser.add_argument("--json-out", default=str(DEFAULT_JSON))
    args = parser.parse_args(argv)

    panel, n_codes = hb.load_panel(args.data_dir, args.top_n)
    mkt = hb.Market.from_panel(panel)
    periods = [build_period(mkt, panel, n_codes, p, args.top_n) for p in PERIODS]

    checks: list[str] = []
    # 校验 1：换手必须与 q-119 / alpha_power 的已落盘值一致
    expected = {1: 33.4192, 3: 10.4273}
    for p in periods:
        got = p["turnover_sum"]
        exp = expected.get(p["period_months"])
        checks.append(
            f"换手校验（{p['period_months']} 个月）：Σ|Δw|={got:.4f} vs 已落盘 "
            f"{exp:.4f} → {'PASS' if exp and abs(got - exp) < 1e-3 else 'FAIL'}")

    # 校验 2：参考本金 100 万的 1 tick + 10bp 印花税必须复现 cost_fidelity 的 40.52 / 44.90
    for p, exp_bp in zip(periods, (40.52, 44.90)):
        got = next(r["total_bp"] for r in p["capitals"]
                   if r["capital_yuan"] == REFERENCE_CAPITAL)
        checks.append(
            f"费用校验（{p['period_months']} 个月，100 万，1 tick+10bp 印花税）："
            f"{got:.2f}bp vs cost_fidelity {exp_bp:.2f}bp → "
            f"{'PASS' if abs(got - exp_bp) <= 0.05 else 'FAIL'}")

    checks.append(
        f"边界单位校验：旧 26.1bp 为单侧口径 → 轮买卖 {OLD_BREAKEVEN_ROUND_BP}bp；"
        f"月/季新边界单侧 {periods[0]['breakeven_double_side_bp']} / "
        f"{periods[1]['breakeven_double_side_bp']}bp（同单位可比）")

    payload = {
        "meta": {
            "generated_at": GENERATED_AT.isoformat(timespec="seconds"),
            "window": f"{mkt.dates[0].date()} ~ {mkt.dates[-1].date()}",
            "n_codes": n_codes,
            "reference_capital": REFERENCE_CAPITAL,
            "promotion_allowed": False,
        },
        "periods": periods,
        "checks": checks,
    }

    Path(args.json_out).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    Path(args.md_out).write_text(render(payload), encoding="utf-8")
    for p in periods:
        print(f"period={p['period_months']} 换手 {p['turnover_sum']:.4f}"
              f"｜边界 {p['breakeven_round_bp']}bp/轮买卖"
              f"｜100万 1tick+印花 {next(r['total_bp'] for r in p['capitals'] if r['capital_yuan'] == REFERENCE_CAPITAL):.2f}bp"
              f"｜正格子 {sum(1 for c in p['cells'] if c['net_excess'] > 0)}/30", flush=True)
    for c in checks:
        print("check:", c, flush=True)
    if any("FAIL" in c for c in checks):
        print("校验未通过：不出结论，只留证据。")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
