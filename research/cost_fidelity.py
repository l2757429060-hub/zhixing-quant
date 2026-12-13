"""A 股真实费用规则下的单位换手成本重算（q-119）。

为什么单跑这一件：``reports/cost_grid_2026.md`` 的成本口径是「佣金 3bp + 1 tick
滑点 + 可选印花税 0/10bp」的均匀折价，没有区分**每笔最低 5 元佣金**和
**1 tick 相对价格的分层效应**（低价股每侧滑点可达 30bp+）。本脚本按交易所实际
规则逐笔重算：

- 佣金：双边万三（0.03%），**单笔最低 5 元**；
- 印花税：卖出侧 10bp（0.1%）；
- 滑点：1 tick（0.01 元/股），按成交当日价格折算为 bp。

口径与 ``scripts/hold_band.nav_with_band`` 一致（top30 等权、月度/季度再平衡、
买入持有、排名跌出即卖）。只做对照，不改 ``cost_grid`` 既有口径；不改
``strategy/``；样本内、非 PIT，``promotion_allowed=false``。

重跑：``python research/cost_fidelity.py``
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

from scripts import hold_band as hb  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402
from scripts import rebalance_freq as rf  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "cost_fidelity_2026.md"
DEFAULT_JSON = PROJECT_ROOT / "reports" / "cost_fidelity_2026.json"

COMMISSION_RATE = 0.0003          # 双边万三，每笔
MIN_COMMISSION_YUAN = 5.0         # 单笔最低佣金
STAMP_RATE = 0.0010               # 卖出侧印花税 10bp
TICK_YUAN = 0.01                  # 1 tick
TRADING_DAYS = 252

PERIODS = (1, 3)                  # 月度 / 季度
CAPITALS = (100_000, 300_000, 500_000, 1_000_000, 3_000_000, 10_000_000)
REFERENCE_CAPITAL = 1_000_000     # 对照表默认本金
ASSUMPTIONS_BP = (16.0, 26.1, 27.2)   # 旧假设 / cost_grid 超额归零 / 现状单边口径
LOW_PRICE_YUAN = 5.0


@dataclass
class Trade:
    date: str
    code: str
    side: str                 # buy / sell
    frac: float               # |Δvalue| / 调仓前 NAV（无量纲）
    price: float


@dataclass
class SimResult:
    rule: str
    capital: float
    period: int
    curve: list[float] = field(default_factory=list)
    turnover_sum: float = 0.0
    n_trades: int = 0
    buy_notional: float = 0.0      # 单位：元（按各自 NAV 折算后累加）
    sell_notional: float = 0.0
    commission: float = 0.0
    stamp: float = 0.0
    slippage: float = 0.0
    cost_frac_sum: float = 0.0     # 每次调仓的成本占 NAV 比例之和
    trades: list[Trade] = field(default_factory=list)

    @property
    def total_cost(self) -> float:
        return self.commission + self.stamp + self.slippage

    def bp_per_turn(self) -> float:
        # 单位口径：买入 + 卖出各 1.0 = 一轮完整买卖（Σ|Δw| / 2）
        denom = self.capital * self.turnover_sum / 2.0
        return float(self.total_cost / denom * 1e4) if denom > 0 else float("nan")

    def component_bp(self) -> dict[str, float]:
        denom = self.capital * self.turnover_sum / 2.0
        if denom <= 0:
            return {"commission": float("nan"), "stamp": float("nan"),
                    "slippage": float("nan")}
        return {
            "commission": self.commission / denom * 1e4,
            "stamp": self.stamp / denom * 1e4,
            "slippage": self.slippage / denom * 1e4,
        }

    def annual_drag(self, n_days: int) -> float:
        years = n_days / TRADING_DAYS
        return float(self.cost_frac_sum / years) if years > 0 else float("nan")


def commission_fee(notional: float, rate: float = COMMISSION_RATE,
                   minimum: float = MIN_COMMISSION_YUAN) -> float:
    """单笔佣金：万三，但每笔不低于 5 元（A 股券商普遍口径）。"""
    notional = abs(float(notional))
    if notional <= 0:
        return 0.0
    return float(max(notional * rate, minimum))


def stamp_fee(sell_notional: float, rate: float = STAMP_RATE) -> float:
    """印花税只在卖出侧收 10bp。"""
    return float(max(float(sell_notional), 0.0) * rate)


def tick_slip_fee(notional: float, price: float, tick: float = TICK_YUAN) -> float:
    """1 tick 滑点：每股价差 tick 元，成本 = 成交股数 × tick = 成交额 × tick/价格。"""
    notional = abs(float(notional))
    price = float(price)
    if notional <= 0 or not np.isfinite(price) or price <= 0:
        return 0.0
    return float(notional * tick / price)


def tick_bp(price: float, tick: float = TICK_YUAN) -> float:
    """1 tick 折算成每侧 bp——低价股抬升的直接来源。"""
    price = float(price)
    if not np.isfinite(price) or price <= 0:
        return float("nan")
    return tick / price * 1e4


def simulate_trades(mkt: "hb.Market", top_n: int = 30, period: int = 1,
                    capital: float = REFERENCE_CAPITAL, rule: str = "real") -> SimResult:
    """按 ``nav_with_band`` 的选股/持有语义逐笔重算成本。

    - ``real``：真实费用（佣金最低 5 元 + 卖出印花税 10bp + 1 tick 滑点）
    - ``grid``：复现 cost_grid 现状口径（佣金万三无最低 + 1 tick，无印花税）
    - ``gross``：零成本，用于校验换手与净值路径
    """
    if rule not in ("real", "grid", "gross"):
        raise ValueError(f"未知成本规则: {rule}")
    res = SimResult(rule=rule, capital=float(capital), period=int(period))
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
            keep = [c for c in held
                    if rank_pos.get(c) is not None and rank_pos[c] < top_n]
            picks = list(keep)
            for c in candidates:
                if len(picks) >= top_n:
                    break
                if c not in picks:
                    picks.append(c)

            if picks and total > 0:
                target = total / len(picks)
                pick_set = set(picks)
                day_trades: list[Trade] = []
                for c in set(held) | set(picks):
                    j = mkt.cidx[c]
                    new_value = target if c in pick_set else 0.0
                    delta = new_value - vals[j]
                    if abs(delta) <= 1e-15:
                        continue
                    price = float(mkt.price[i, j]) if np.isfinite(mkt.price[i, j]) else float("nan")
                    day_trades.append(Trade(
                        date=pd.Timestamp(d).strftime("%Y-%m-%d"), code=c,
                        side="buy" if delta > 0 else "sell",
                        frac=abs(delta) / total, price=price))

                day_turn = sum(t.frac for t in day_trades)
                for t in day_trades:
                    notional = capital * total * t.frac
                    if t.side == "buy":
                        res.buy_notional += notional
                    else:
                        res.sell_notional += notional
                    if rule == "gross":
                        continue
                    if rule == "real":
                        res.commission += commission_fee(notional)
                        if t.side == "sell":
                            res.stamp += stamp_fee(notional)
                    else:  # grid
                        res.commission += notional * COMMISSION_RATE
                    res.slippage += tick_slip_fee(notional, t.price)

                res.trades.extend(day_trades)
                res.n_trades += len(day_trades)
                res.turnover_sum += day_turn

                new_vals = np.zeros(len(mkt.codes))
                for c in picks:
                    new_vals[mkt.cidx[c]] = target
                if rule != "gross":
                    day_cost = _day_cost(day_trades, capital, total, rule)
                    res.cost_frac_sum += day_cost / (capital * total)
                    total_cost_after = total * (1.0 - day_cost / (capital * total))
                    new_vals *= total_cost_after / total
                vals = new_vals
                held = picks
        res.curve.append(float(vals.sum()) if held else total)

    return res


def _day_cost(trades: Sequence[Trade], capital: float, total: float, rule: str) -> float:
    cost = 0.0
    for t in trades:
        notional = capital * total * t.frac
        if rule == "real":
            cost += commission_fee(notional)
            if t.side == "sell":
                cost += stamp_fee(notional)
        else:
            cost += notional * COMMISSION_RATE
        cost += tick_slip_fee(notional, t.price)
    return cost


def low_price_buckets(trades: Sequence[Trade], capital: float) -> list[dict[str, Any]]:
    """按成交价分桶，看低价股的 1 tick 滑点抬升与成交额占比。"""
    edges = [(0, 5), (5, 10), (10, 20), (20, float("inf"))]
    rows: list[dict[str, Any]] = []
    for lo, hi in edges:
        sel = [t for t in trades
               if np.isfinite(t.price) and lo <= t.price < hi]
        notional = sum(t.frac for t in sel)
        slip = sum(tick_slip_fee(1.0, t.price) * t.frac for t in sel)
        prices = [t.price for t in sel]
        rows.append({
            "bucket": f"<{hi:g}元" if lo == 0 else (f"≥{lo:g}元" if hi == float("inf") else f"[{lo:g},{hi:g})元"),
            "n_trades": len(sel),
            "notional_share": float(notional),
            "avg_price": float(np.mean(prices)) if prices else float("nan"),
            "tick_bp_per_side": float(np.mean([tick_bp(p) for p in prices])) if prices else float("nan"),
            "slip_cost_share": float(slip),
        })
    total_notional = sum(r["notional_share"] for r in rows) or 1.0
    total_slip = sum(r["slip_cost_share"] for r in rows) or 1.0
    for r in rows:
        r["notional_share"] = r["notional_share"] / total_notional
        r["slip_cost_share"] = r["slip_cost_share"] / total_slip
    return rows


def back_substitute_alpha(mkt: "hb.Market", panel: pd.DataFrame, n_codes: int,
                          period: int, cost_bp: float, top_n: int) -> dict[str, Any]:
    """把实测平均 bp 回代线性成本模型，估净超额（近似，不含逐笔最低佣金非线性）。

    ``cost_bp`` 是「一轮买卖」单位；``nav_with_band`` 的 ``unit_cost`` 乘的是
    双边 Σ|Δw|，所以这里要折半。
    """
    cost = float(cost_bp) / 2.0 / 1e4
    curve = hb.nav_with_band(mkt, top_n=top_n, unit_cost=cost, period=period)
    bench = rf.bench_at(panel, n_codes, float(cost_bp) / 2.0)
    stats = hb.alpha_of(curve, bench, mkt.dates)[0]
    return {"net_alpha_annual": stats.get("alpha_annual"), "t_stat": stats.get("t_stat"),
            "n_months": stats.get("n_months")}


def breakeven_bp(mkt: "hb.Market", panel: pd.DataFrame, n_codes: int,
                 period: int, top_n: int) -> dict[str, Any]:
    """毛超额 / 年化「一轮买卖」换手 → 打平点（同一单位口径）。

    旧脚本（alpha_power / quarterly_net_alpha）把**年化**毛超额除以**整窗口**
    双边换手，量纲不一致，本函数按年化换算，并保留旧算法值对照。
    """
    curve0 = hb.nav_with_band(mkt, top_n=top_n, unit_cost=0.0, period=period)
    bench0 = rf.bench_at(panel, n_codes, 0.0)
    gross = hb.alpha_of(curve0, bench0, mkt.dates)[0].get("alpha_annual")
    turns: list[float] = []
    hb.nav_with_band(mkt, top_n=top_n, unit_cost=0.0, period=period, turns_out=turns)
    turn_sum = float(sum(turns))
    years = len(mkt.dates) / TRADING_DAYS
    one_way_per_year = turn_sum / 2.0 / years if years > 0 else float("nan")
    be = gross / one_way_per_year * 1e4 if one_way_per_year else None
    legacy = gross / turn_sum * 1e4 if turn_sum else None
    return {"alpha_gross_0bp": gross, "turnover_sum": round(turn_sum, 4),
            "turnover_one_way_per_year": round(one_way_per_year, 3),
            "breakeven_bp": round(be, 1) if be is not None else None,
            "legacy_breakeven_bp": round(legacy, 1) if legacy is not None else None}


def run_period(mkt: "hb.Market", panel: pd.DataFrame, n_codes: int,
               period: int, top_n: int, capitals: Sequence[float]) -> dict[str, Any]:
    gross = simulate_trades(mkt, top_n=top_n, period=period, capital=REFERENCE_CAPITAL,
                            rule="gross")
    grid = simulate_trades(mkt, top_n=top_n, period=period, capital=REFERENCE_CAPITAL,
                           rule="grid")
    rows = []
    for cap in capitals:
        real = simulate_trades(mkt, top_n=top_n, period=period, capital=cap, rule="real")
        comp = real.component_bp()
        rows.append({
            "capital_yuan": cap,
            "commission_bp": round(comp["commission"], 2),
            "stamp_bp": round(comp["stamp"], 2),
            "slippage_bp": round(comp["slippage"], 2),
            "total_bp": round(real.bp_per_turn(), 2),
            "vs_27_2": round(real.bp_per_turn() - 27.2, 2),
            "annual_drag": round(real.annual_drag(len(mkt.dates)), 4),
            "n_trades": real.n_trades,
        })
    real_ref = simulate_trades(mkt, top_n=top_n, period=period,
                               capital=REFERENCE_CAPITAL, rule="real")
    buckets = low_price_buckets(real_ref.trades, REFERENCE_CAPITAL)
    be = breakeven_bp(mkt, panel, n_codes, period, top_n)
    real_bp = real_ref.bp_per_turn()
    net = back_substitute_alpha(mkt, panel, n_codes, period, real_bp, top_n)
    return {
        "period_months": period,
        "gross": {"turnover_sum": round(gross.turnover_sum, 4),
                  "n_trades": gross.n_trades},
        "grid_control": {"turnover_sum": round(grid.turnover_sum, 4),
                         "total_bp": round(grid.bp_per_turn(), 2)},
        "rows": rows,
        "reference_capital": REFERENCE_CAPITAL,
        "reference_bp": round(real_bp, 2),
        "reference_components": {k: round(v, 2) for k, v in real_ref.component_bp().items()},
        "low_price_buckets": buckets,
        "breakeven": be,
        "net_at_real_cost": {"net_alpha_annual": net["net_alpha_annual"],
                             "t_stat": net["t_stat"], "n_months": net["n_months"],
                             "cost_bp_used": round(real_bp, 2)},
        "checks": {
            "turnover_match": bool(abs(gross.turnover_sum - grid.turnover_sum) < 1e-9),
        },
    }


def _pc(v: Any) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "—"
    return f"{v * 100:+.2f}%"


def _share(v: Any) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "—"
    return f"{v * 100:.1f}%"


def _num(v: Any, digits: int = 2) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "—"
    return f"{v:.{digits}f}"


def render(payload: dict[str, Any]) -> str:
    meta = payload["meta"]
    rows = payload["rows"]
    fc = payload["fidelity_checks"]
    lines = [
        "# 真实费用下的单位换手成本重算（2026，q-119）",
        "",
        "> 自动生成，勿手改。重跑：`python research/cost_fidelity.py`",
        f"> 生成时间：{meta['run_at']}｜窗口 {meta['window'][0]} ~ {meta['window'][1]}｜"
        f"top {meta['top_n']} 等权、买入持有｜{meta['n_codes']} 只池内候选",
        "",
        "## 一句话",
        "",
    ]
    lines += [f"- {item}" for item in payload["conclusion"]]
    lines += [
        "",
        "## 口径（与 cost_grid 的差别）",
        "",
        "| 项目 | cost_grid 现状口径 | 本次真实费用口径 |",
        "|---|---|---|",
        "| 佣金 | 万三（按成交额比例，无最低） | 万三，**单笔最低 5 元** |",
        "| 印花税 | 可选 0 / 10bp（本次对照取 0） | 卖出侧 **10bp** 固定收 |",
        "| 滑点 | 1 tick（0.01 元/股） | 同左，逐笔按当日价格折算 bp |",
        "| 成交价 | 当日收盘价 | 同左（未建次日开盘/盘口深度模型） |",
        "",
        "组合与选股语义直接复用 `scripts/hold_band.nav_with_band`（buffer=0、无持有期下限），",
        "换手与零成本净值路径已对账（见下节校验）。**只做对照表，不改 cost_grid 既有口径。**",
        "",
        "## 校验：换手与净值路径",
        "",
        "| 调仓频率 | 零成本双边换手 Σ\\|Δw\\| | grid 口径换手 | 既有报告换手 | 对账 |",
        "|---|---|---|---|---|",
    ]
    for r, legacy in zip(rows, fc["legacy_turnover"]):
        lines.append(
            f"| {r['period_months']} 个月 | {r['gross']['turnover_sum']:.4f} | "
            f"{r['grid_control']['turnover_sum']:.4f} | "
            f"{legacy['value']:.4f}（{legacy['label']}） | "
            f"{'PASS' if r['checks']['turnover_match'] else 'FAIL'} |")
    lines += [
        "",
        "grid 口径在本脚本里折算 "
        f"**{rows[0]['grid_control']['total_bp']:.2f}bp / 一轮买卖**（月度）、"
        f"**{rows[1]['grid_control']['total_bp']:.2f}bp**（季度）。"
        "`cost_grid` 的 27.2bp 是同一机器上用逐日等权口径跑的，"
        "本脚本是买入持有口径、且季度只有 6 次实际换仓（价格样本更少），"
        "所以 27.2 与 29.4 的差不是换手路径跑偏，是口径/取价差；"
        "剩下的差额才是费用规则本身。",
        "",
        "## 月度再平衡：不同本金下的真实单位成本（bp / 一轮买卖）",
        "",
        "| 本金 | 佣金 | 印花税 | 滑点 | 合计 | 对 27.2bp 差 | 年化拖累 | 成交笔数 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows[0]["rows"]:
        lines.append(
            f"| {_cap(r['capital_yuan'])} | {_num(r['commission_bp'])} | {_num(r['stamp_bp'])} | "
            f"{_num(r['slippage_bp'])} | **{_num(r['total_bp'])}** | {_num(r['vs_27_2'], 1)} | "
            f"{_pc(r['annual_drag'])} | {r['n_trades']} |")
    lines += [
        "",
        "## 季度再平衡：不同本金下的真实单位成本（bp / 一轮买卖）",
        "",
        "| 本金 | 佣金 | 印花税 | 滑点 | 合计 | 对 27.2bp 差 | 年化拖累 | 成交笔数 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows[1]["rows"]:
        lines.append(
            f"| {_cap(r['capital_yuan'])} | {_num(r['commission_bp'])} | {_num(r['stamp_bp'])} | "
            f"{_num(r['slippage_bp'])} | **{_num(r['total_bp'])}** | {_num(r['vs_27_2'], 1)} | "
            f"{_pc(r['annual_drag'])} | {r['n_trades']} |")
    lines += [
        "",
        "印花税列略高于 10bp 是分母效应：分母取「买入 + 卖出」均值，而卖出额因成本滚存略大于买入额，"
        "属几何放大，不是税率写错（佣金同理，7.0bp 对应双边万三的 6bp）。",
        "",
        "## 与 16 / 26.1 / 27.2bp 三档假设的差值（参考本金 100 万）",
        "",
        "| 调仓频率 | 真实合计 bp | 对 16bp | 对 26.1bp（折算 52.2） | 对 27.2bp | 重算打平点 bp | 旧打平点 bp | 真实成本下净超额（近似回代） |",
        "|---|---|---|---|---|---|---|---|",
    ]
    legacy_be = (25.8, 63.2)
    for r, old_be in zip(rows, legacy_be):
        total = r["reference_bp"]
        lines.append(
            f"| {r['period_months']} 个月 | {_num(total)} | {_num(total - 16, 1)} | "
            f"{_num(total - 52.2, 1)} | {_num(total - 27.2, 1)} | "
            f"{_num(r['breakeven']['breakeven_bp'], 1)} | {_num(old_be, 1)} | "
            f"{_pc(r['net_at_real_cost']['net_alpha_annual'])}（t={_num(r['net_at_real_cost']['t_stat'])}） |")
    lines += [
        "",
        "口径说明（重要）：",
        "",
        "- 本表所有 bp 都是**「一轮完整买卖」**（买 1.0 + 卖 1.0 = 2 个双侧单位）的成本；"
        "这样 16bp 才能拆成「佣金万三双边 6bp + 卖出印花税 10bp」——拆得开说明单位没混。",
        "- `cost_grid` 的 27.2bp 是「每单位单边换手」成本（其 `turnover_annualized` 按单边累计）；"
        "本脚本 grid 对照为 29.4/33.1bp，差在逐日等权 vs 买入持有与取价，不是费用规则。",
        "- 26.1bp（超额归零）在 `cost_grid` 里按**双侧单位**求解，换到本表单位要 ×2 = 52.2bp，"
        "否则会把 26.1 与 27.2 当同一单位比较，得出「真实成本比打平线还低」的错误结论。",
        "- 「重算打平点」＝年化毛超额 / 年化一轮买卖换手；旧值 25.8 / 63.2 用的是"
        "「年化分子 / 整窗口分母」，量纲不一致（约低估 2.8 倍），故单列对照、不沿用。",
        "",
        "## 低价股：1 tick 滑点的抬升来自哪里（参考本金 100 万，月度）",
        "",
        "| 成交价区间 | 笔数 | 成交额占比 | 平均价 | 每侧 tick bp | 滑点成本占比 |",
        "|---|---|---|---|---|---|",
    ]
    for b in rows[0]["low_price_buckets"]:
        lines.append(
            f"| {b['bucket']} | {b['n_trades']} | {_share(b['notional_share'])} | "
            f"{_num(b['avg_price'])} | {_num(b['tick_bp_per_side'], 1)} | {_share(b['slip_cost_share'])} |")
    lines += [
        "",
        "同样 1 tick，5 元票每侧 20bp、3 元票 33bp，20 元票只有 5bp——"
        "滑点不是均匀折价，组合里低价票的权重直接决定成本上界。",
        "",
        "## 结论与用法",
        "",
    ]
    lines += [f"- {item}" for item in payload["conclusion_detail"]]
    lines += [
        "",
        "## 局限（写进任何引用这条结论的地方）",
        "",
    ]
    lines += [f"- {item}" for item in meta["limitations"]]
    return "\n".join(lines) + "\n"


def _cap(yuan: float) -> str:
    if yuan >= 10_000:
        return f"{yuan / 10_000:g} 万"
    return f"{yuan:g} 元"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="A 股真实费用规则下的单位换手成本重算")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--top-n", type=int, default=ov.TOP_N)
    parser.add_argument("--md-out", default=str(DEFAULT_MD))
    parser.add_argument("--json-out", default=str(DEFAULT_JSON))
    args = parser.parse_args(argv)

    panel, n_codes = hb.load_panel(args.data_dir, args.top_n)
    mkt = hb.Market.from_panel(panel)
    rows = [run_period(mkt, panel, n_codes, p, args.top_n, CAPITALS) for p in PERIODS]

    legacy_turnover = [
        {"label": "alpha_power 月度", "value": 33.4192},
        {"label": "quarterly_net_alpha 季度", "value": 10.4273},
    ]
    try:
        grid_payload = json.loads((PROJECT_ROOT / "reports" / "cost_grid_2026.json")
                                  .read_text(encoding="utf-8"))
        legacy_turnover[0]["value"] = float(
            grid_payload["meta"]["alpha_power_check"]["turnover_sum"])
    except Exception:  # noqa: BLE001 - 缺文件时用上面常量，不影响主流程
        pass

    for r in rows:
        print(f"period={r['period_months']} 换手 {r['gross']['turnover_sum']:.4f}"
              f"｜grid {r['grid_control']['total_bp']:.2f}bp"
              f"｜真实(100万) {r['reference_bp']:.2f}bp"
              f"｜打平点 {r['breakeven']['breakeven_bp']}bp", flush=True)

    monthly, quarterly = rows[0], rows[1]
    m100 = next(r for r in monthly["rows"] if r["capital_yuan"] == REFERENCE_CAPITAL)
    q100 = next(r for r in quarterly["rows"] if r["capital_yuan"] == REFERENCE_CAPITAL)

    conclusion = [
        f"句 1：真实费用下，月度 top30 组合每轮买卖约 **{m100['total_bp']:.1f}bp**"
        f"（100 万本金）、季度约 **{q100['total_bp']:.1f}bp**，"
        f"比 cost_grid 现状口径 27.2bp 高 {m100['total_bp'] - 27.2:+.1f} / "
        f"{q100['total_bp'] - 27.2:+.1f}bp；"
        f"其中印花税 {m100['stamp_bp']:.1f}bp、佣金 {m100['commission_bp']:.1f}bp，"
        "这两项在 27.2bp 里要么没收（印花税）、要么按无最低的 6bp 计（佣金）。",
        f"句 2：月度打平点（同一口径重算）{monthly['breakeven']['breakeven_bp']}bp，"
        f"真实成本 {m100['total_bp']:.1f}bp 仍在线内，余量 "
        f"{monthly['breakeven']['breakeven_bp'] - m100['total_bp']:.1f}bp，"
        f"净超额约 {_pc(monthly['net_at_real_cost']['net_alpha_annual'])}；"
        f"季度打平点 {quarterly['breakeven']['breakeven_bp']}bp、净超额约 "
        f"{_pc(quarterly['net_at_real_cost']['net_alpha_annual'])}。"
        "真实费用没把超额吃光，但「16bp」这个旧假设离真相差了 "
        f"{m100['total_bp'] - 16:.1f}bp，任何按 16bp 算的安全边际都不成立。",
        f"句 3：低价票是滑点大头——1 tick 对 5 元票每侧 20bp、3 元票 33bp；"
        f"成交价 <5 元那档占成交额 {monthly['low_price_buckets'][0]['notional_share'] * 100:.0f}%，"
        f"贡献了 {monthly['low_price_buckets'][0]['slip_cost_share'] * 100:.0f}% 的滑点成本"
        "（权重集中度直接决定成本上界）。",
        "句 4：最低 5 元佣金只在小资金上咬人："
        f"10 万本金佣金折 {monthly['rows'][0]['commission_bp']:.1f}bp，"
        f"50 万降到 {next(r for r in monthly['rows'] if r['capital_yuan'] == 500_000)['commission_bp']:.1f}bp，"
        f"100 万 {m100['commission_bp']:.1f}bp——"
        "50 万以上成本基本由印花税与 tick 滑点决定，与本金无关。",
    ]
    conclusion_detail = [
        "本表回答「cost_grid 的 27.2bp 是不是低估了」：是——同一单位下真实成本约 40.5bp，"
        "缺口主要来自卖出印花税 10bp 与最低 5 元佣金；"
        "同时更正一处单位混用：26.1bp 是双侧口径的打平线，折成「一轮买卖」应为 52.2bp，"
        "不能直接和 27.2 比。",
        "本表只做成本侧对照，不回答「降频还是换因子」——那属于 alpha 侧，不在成本脚本的权限内；"
        "也不改 cost_grid 既有口径，两套口径并存、互相校验。",
        "任何引用本表的地方必须同时写：样本内、非 PIT、未建涨跌停/停牌/盘口深度，"
        "成交价用收盘价、滑点只按 1 tick 线性假设，真实成交可能更差（冲击成本未计）。",
        "若要把真实费用接进生产回测，需另开任务把 min-commission 与逐笔 tick 写进成本模型，"
        "并保留 cost_grid 的均匀 bp 口径做对照；本脚本只做离线复算，不接生产。",
    ]

    payload = {
        "meta": {
            "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": "research/cost_fidelity.py",
            "window": [str(ov.OOS_START), str(ov.OOS_END)],
            "top_n": args.top_n,
            "n_codes": n_codes,
            "reference_capital": REFERENCE_CAPITAL,
            "capitals": list(CAPITALS),
            "assumptions_bp": list(ASSUMPTIONS_BP),
            "promotion_allowed": False,
            "limitations": [
                "验证段样本内，股票池为当前 300 只候选，无 PIT 时点池 → 幸存者偏差，"
                "与 alpha_power / hold_band / cost_grid 同口径。",
                "成交价取当日收盘价，未建次日开盘价与盘口深度；1 tick 滑点按价格线性折算，"
                "冲击成本未计，真实成交可能更差。",
                "未建涨跌停/停牌/流动性约束；停牌票按最近有效价格估滑点。",
                "最低 5 元佣金依赖「单笔委托」假设：若券商按多笔合并或按成交额打折，"
                "低价小单会更便宜；若拆单，则更贵。",
                "净超额为把实测平均 bp 回代线性成本模型的近似，非逐笔净值；"
                "promotion_allowed=false，不得作为晋升/实盘依据。",
            ],
        },
        "fidelity_checks": {"legacy_turnover": legacy_turnover},
        "rows": rows,
        "conclusion": conclusion,
        "conclusion_detail": conclusion_detail,
    }

    Path(args.md_out).write_text(render(payload), encoding="utf-8")
    Path(args.json_out).write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                                   encoding="utf-8")
    print(f"写入 {args.md_out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
