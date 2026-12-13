"""成交与费用口径的契约实现。

A 股默认口径只有一份实现：utils/execution_policy.py。
本类只是把它包成对象，供需要注入不同口径的场景（模拟盘、未来的其他市场）替换；
默认行为逐项委托，不复制任何公式。

    from core.execution import ExecutionPolicy
    policy = ExecutionPolicy()
    policy.can_fill(code, current, previous, "buy")
"""
from __future__ import annotations

from typing import Any

from utils import execution_policy as _policy


class ExecutionPolicy:
    """A 股默认口径：T+1、涨跌停不可成交、卖出印花税、滑点、固定离场。"""

    name = "cn_a_share"

    def market_rows(self, df: Any, today: Any):
        return _policy.market_rows(df, today)

    def can_fill(self, code: str, current: Any, previous: Any, side: str,
                 entry_date: Any = None, date: Any = None) -> bool:
        return _policy.can_fill(code, current, previous, side, entry_date, date)

    def slippage_rate(self, previous: Any, fallback: float = 0.002) -> float:
        return _policy.slippage_rate(previous, fallback)

    def exit_decision(self, strategy: Any, entry_price: float, previous: Any,
                      open_price: float, held_days: int, hold_days: int = 20,
                      take_profit: float = .15, stop_loss: float = -.05,
                      dynamic: bool = True, b1_confirmed: bool = False):
        return _policy.exit_decision(
            strategy, entry_price, previous, open_price, held_days,
            hold_days, take_profit, stop_loss, dynamic, b1_confirmed,
        )

    def sell_date_allowed(self, entry_date: Any, exit_date: Any) -> bool:
        return _policy.sell_date_allowed(entry_date, exit_date)

    def commission(self, amount: float, rate: float = 0.0003) -> float:
        return _policy.commission(amount, rate)

    def stamp_tax_rate(self, date: Any, override: float | None = None) -> float:
        return _policy.stamp_tax_rate(date, override)

    def strategy_key(self, strategy: Any) -> str:
        return _policy.strategy_key(strategy)

    def positive(self, value: Any) -> bool:
        return _policy.positive(value)


__all__ = ["ExecutionPolicy"]
