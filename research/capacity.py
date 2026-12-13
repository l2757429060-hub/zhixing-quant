"""容量约束的纯函数层：ADV20 → 资金上限 → 参与度 → 冲击 → 可承受换手。

这里只做数学，不读行情、不写报表：

- 数据装载与渲染在 ``scripts/capacity.py``，它 import 本模块，**不另抄一份公式**；
- 单测只 import 本模块，不触发 ``oos_validate`` 的行情/因子依赖，跑得快。

口径（与 ``scripts/oos_validate`` / ``scripts/cost_grid`` 对齐）：

- 资金上限 ``C* = min_i(top_n × pct × ADV20_i)``，ADV20 = 20 日成交额（元）均值再 ``shift(1)``；
- 换手按**单边**计，月度再平衡 = 12 次/年；
- 每单位（买+卖）换手成本 = 16bp 基数 + 冲击（模型）；
- 冲击按平方根律 ``impact_bp = κ × sqrt(p / 1%)``，κ = 10/20bp 只是**假设量级**，不是实测。
"""

from __future__ import annotations

import math
from typing import Any, Iterable, Sequence

import numpy as np

# 与 ``scripts/oos_validate`` 对齐的默认值（改这里要同步改那边）
TOP_N = 30
CAP_PCT = 0.05
REBALANCES_PER_YEAR = 12.0
BASE_COST_BP = 16.0
BREAKEVEN_BP = 26.1         # cost_grid 买入持有口径的超额归零边界（reports/cost_grid_2026.md）
CROSS_CHECK_BP = 25.8       # alpha_power 独立实现的打平点，只作互证（两套差 0.3bp）


def cap_notional(adv_yuan: float, top_n: int = TOP_N, pct: float = CAP_PCT) -> float:
    """单只持仓的容量名义上限：仓位 ``C/top_n ≤ pct×ADV`` → ``C ≤ top_n×pct×ADV``。

    ``adv`` 为「截至前一交易日」的 20 日日均成交额（元）。非有限或 ≤0 返回 ``nan``，
    代表「这条没有容量信息」，不是「容量无限」。
    """
    adv = float(adv_yuan)
    if not math.isfinite(adv) or adv <= 0:
        return float("nan")
    if top_n <= 0:
        raise ValueError("top_n 必须为正")
    if not 0 < pct <= 1:
        raise ValueError("pct 必须在 (0, 1] 内")
    return float(top_n) * float(pct) * adv


def portfolio_capacity(advs: Iterable[float], top_n: int = TOP_N,
                       pct: float = CAP_PCT) -> dict[str, Any]:
    """``C* = min_i(cap_notional_i)``；取 min 不取均值——最薄的那只票卡住整个组合。

    ``binding_index`` 对应传入顺序（0-based），便于把「哪只票卡住容量」对回原表。
    """
    vals = [cap_notional(a, top_n, pct) for a in advs]
    finite = [(i, v) for i, v in enumerate(vals) if math.isfinite(v)]
    if not finite:
        return {"c_star": float("nan"), "binding_index": None,
                "n": len(vals), "n_valid": 0, "cap_notionals": vals, "median": float("nan")}
    idx, tight = min(finite, key=lambda t: t[1])
    return {
        "c_star": float(tight),
        "binding_index": int(idx),
        "n": len(vals),
        "n_valid": len(finite),
        "cap_notionals": vals,
        "median": float(np.median([v for _, v in finite])),
    }


def participation(one_way_turnover: float, utilization: float,
                  top_n: int = TOP_N, pct: float = CAP_PCT) -> float:
    """单票在一次再平衡里的盘口参与率（假设当日一次性成交）。

    单票成交额 = 单边换手 × ``C/top_n``，而 ``C = utilization × C*``、``C* = top_n×pct×ADV``
    → ``p = one_way_turnover × pct × utilization``（ADV 被约掉，所以与单票大小无关）。
    """
    if not math.isfinite(one_way_turnover) or not math.isfinite(utilization) or utilization <= 0:
        return float("nan")
    return float(one_way_turnover) * float(pct) * float(utilization)


def impact_bp(p: float, kappa_bp: float, ref: float = 0.01) -> float:
    """平方根冲击律：``impact = κ × sqrt(p / ref)``，p 与 ref 同为参与率（小数）。

    κ 的单位是「参与率 = ref（默认 1%）时的冲击 bp」。``p ≤ 0`` 或非有限时冲击为 0。
    """
    if not math.isfinite(p) or p <= 0 or not math.isfinite(kappa_bp) or kappa_bp <= 0:
        return 0.0
    if ref <= 0:
        raise ValueError("ref 必须为正")
    return float(kappa_bp) * math.sqrt(float(p) / float(ref))


def cost_per_turnover(turnover_annual: float, util: float, kappa_bp: float,
                      base_bp: float = BASE_COST_BP, top_n: int = TOP_N,
                      pct: float = CAP_PCT,
                      rebalances_per_year: float = REBALANCES_PER_YEAR) -> float:
    """每单位换手的综合成本 bp：16bp 基数 + 冲击（冲击随自身换手变化）。"""
    one_way_rebal = float(turnover_annual) / float(rebalances_per_year)
    p = participation(one_way_rebal, util, top_n, pct)
    return float(base_bp) + impact_bp(p, kappa_bp)


def required_turnover(util: float, base_turnover: float, kappa_bp: float,
                      base_bp: float = BASE_COST_BP, top_n: int = TOP_N,
                      pct: float = CAP_PCT,
                      rebalances_per_year: float = REBALANCES_PER_YEAR) -> float:
    """成本预算固定为 ``T0×base_bp`` 时，容量利用率 ``util`` 下允许的最大年度单边换手。

    解 ``T × (base_bp + impact(T)) = T0 × base_bp``。T→0 时左式→0，左式随 T 单调增，
    所以根唯一且 ≤ T0（降换手本身也会降参与度、降冲击，所以是真解不是近似）。
    """
    budget = float(base_turnover) * float(base_bp)
    if not math.isfinite(util) or util <= 0 or not math.isfinite(budget):
        return float("nan")
    if kappa_bp <= 0:
        return float(base_turnover)

    def lhs(t: float) -> float:
        return t * cost_per_turnover(t, util, kappa_bp, base_bp, top_n, pct,
                                     rebalances_per_year)

    lo, hi = 0.0, float(base_turnover)
    if lhs(hi) <= budget:
        return float(base_turnover)
    for _ in range(80):
        mid = (lo + hi) / 2.0
        if lhs(mid) > budget:
            hi = mid
        else:
            lo = mid
    return float((lo + hi) / 2.0)


def breakeven_turnover(util: float, kappa_bp: float, breakeven_bp: float = BREAKEVEN_BP,
                       base_bp: float = BASE_COST_BP, top_n: int = TOP_N,
                       pct: float = CAP_PCT,
                       rebalances_per_year: float = REBALANCES_PER_YEAR) -> float:
    """冲击预算 = 超额打平点 − 成本基数（默认 25.8 − 16 = 9.8bp）时允许的年度换手。

    ``impact = 9.8`` → ``p = ref × (9.8/κ)²``；再由 ``p = (T/rebalances)×pct×util`` 反解 T。
    """
    budget_impact = float(breakeven_bp) - float(base_bp)
    if budget_impact <= 0 or not math.isfinite(util) or util <= 0 or kappa_bp <= 0:
        return 0.0
    p_max = 0.01 * (budget_impact / float(kappa_bp)) ** 2
    return float(rebalances_per_year) * p_max / (float(pct) * float(util))


def tick_cost_bp(close: float, tick_yuan: float = 0.01) -> float:
    """1 tick 滑点折算成「每单位（买+卖）换手」的 bp。

    ``run_simulation`` 里 ``slippage_frac = Σ|Δw| × tick / price``，而 traded = Σ|Δw|，
    所以每单位换手的滑点就是 ``tick / price`` → ``tick/price × 1e4`` bp。
    这部分与规模无关（低价股更贵），是 27.2bp 实测成本的组成部分之一。
    """
    price = float(close)
    if not math.isfinite(price) or price <= 0:
        return float("nan")
    return float(tick_yuan) / price * 1e4


def turnover_curve(utilizations: Sequence[float], base_turnover: float,
                   kappas: Sequence[float] = (10.0, 20.0), **kwargs: Any) -> list[dict[str, Any]]:
    """把利用率 × κ 的换手预算铺成表，供报表/测试共用（避免两边各算一遍）。"""
    rows: list[dict[str, Any]] = []
    for util in utilizations:
        for kappa in kappas:
            rows.append({
                "utilization": float(util),
                "kappa_bp": float(kappa),
                "participation": participation(
                    float(base_turnover) / REBALANCES_PER_YEAR, float(util),
                    kwargs.get("top_n", TOP_N), kwargs.get("pct", CAP_PCT)),
                "required_turnover": required_turnover(float(util), base_turnover, float(kappa), **kwargs),
                "breakeven_turnover": breakeven_turnover(float(util), float(kappa), **kwargs),
            })
    return rows
