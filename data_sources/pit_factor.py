# -*- coding: utf-8 -*-
"""
财务因子表达式 —— 基于既有 ``PITDataLayer`` 的纯函数求值。

每个因子只消费 as-of 可见的 PIT 事实：``get_financial`` 已保证「披露日 <= as_of」
才可见，因此因子值不会使用尚未披露的数字。缺任一输入返回 ``None``（不写 0、
不抛异常），由调用侧按「数据不足」处理。

表达式清单（第一批，全部依赖回填后的财务字段）
================================================
| 因子 | 表达式 | 依赖字段 |
|---|---|---|
| ``roe`` | 归母净利润 / 归母净资产（期末口径） | parent_net_profit, parent_equity |
| ``net_margin`` | 归母净利润 / 营业总收入 | parent_net_profit, revenue |
| ``revenue_yoy`` | 本期营收 / 上年同期营收 - 1 | revenue |
| ``basic_eps`` | 基本每股收益（直取） | basic_eps |
"""
from __future__ import annotations

import logging
from typing import Any, Optional, Callable

from .pit import PITDataLayer

logger = logging.getLogger(__name__)


def _visible_value(layer: PITDataLayer, code: str, field: str, as_of: Any,
                   report_period: Optional[str] = None):
    fact = layer.get_financial(code, field, as_of, report_period=report_period)
    return fact


def factor_roe(layer: PITDataLayer, code: str, as_of: Any,
               report_period: Optional[str] = None) -> Optional[float]:
    profit = _visible_value(layer, code, "parent_net_profit", as_of, report_period)
    if profit is None:
        return None
    equity = _visible_value(layer, code, "parent_equity", as_of, profit.report_period)
    if equity is None or not equity.value:
        return None
    return profit.value / equity.value


def factor_net_margin(layer: PITDataLayer, code: str, as_of: Any,
                      report_period: Optional[str] = None) -> Optional[float]:
    profit = _visible_value(layer, code, "parent_net_profit", as_of, report_period)
    if profit is None:
        return None
    revenue = _visible_value(layer, code, "revenue", as_of, profit.report_period)
    if revenue is None or not revenue.value:
        return None
    return profit.value / revenue.value


def factor_revenue_yoy(layer: PITDataLayer, code: str, as_of: Any,
                       report_period: Optional[str] = None) -> Optional[float]:
    history = layer.get_financial_history(code, "revenue", as_of,
                                         report_period=report_period)
    if len(history) < 2:
        return None
    current = history[-1]
    cur_period = current.report_period
    if not cur_period:
        return None
    prev_year = int(cur_period[:4]) - 1
    month_day = cur_period[5:]
    prior = next(
        (h for h in history
         if h.report_period and h.report_period.startswith(str(prev_year))
         and h.report_period[5:] == month_day),
        None,
    )
    if prior is None or not prior.value:
        return None
    return current.value / prior.value - 1.0


def factor_basic_eps(layer: PITDataLayer, code: str, as_of: Any,
                     report_period: Optional[str] = None) -> Optional[float]:
    fact = _visible_value(layer, code, "basic_eps", as_of, report_period)
    return None if fact is None else fact.value


_FACTORS: dict[str, dict[str, Any]] = {
    "roe": {
        "label": "ROE（期末口径）",
        "expr": "parent_net_profit / parent_equity",
        "eval": factor_roe,
    },
    "net_margin": {
        "label": "销售净利率",
        "expr": "parent_net_profit / revenue",
        "eval": factor_net_margin,
    },
    "revenue_yoy": {
        "label": "营收同比",
        "expr": "revenue(t) / revenue(t-1y) - 1",
        "eval": factor_revenue_yoy,
    },
    "basic_eps": {
        "label": "基本每股收益",
        "expr": "basic_eps",
        "eval": factor_basic_eps,
    },
}


def list_factors() -> list[dict[str, Any]]:
    return [{"name": k, **v} for k, v in _FACTORS.items()]


def evaluate_factor(name: str, layer: PITDataLayer, code: str, as_of: Any,
                    report_period: Optional[str] = None) -> Optional[float]:
    """按名求值；未知因子名返回 None 并告警。"""
    spec = _FACTORS.get(name)
    if spec is None:
        logger.warning("未知财务因子: %s", name)
        return None
    fn: Callable = spec["eval"]
    try:
        return fn(layer, code, as_of, report_period)
    except (TypeError, ZeroDivisionError) as e:
        logger.warning("因子 %s 求值降级: %s", name, e)
        return None
