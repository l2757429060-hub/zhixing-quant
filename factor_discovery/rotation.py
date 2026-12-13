"""把因子目标组合包装成回测引擎可调用的策略。

信号在回测前由横截面因子面板生成；引擎逐日调用 ``select_stocks`` 只做
日期/代码查表，不在这里重新计算因子，避免回测循环里重复读 CSV。
"""
from __future__ import annotations

from typing import Any

import pandas as pd

from strategy.base_strategy import BaseStrategy


class FactorRotationStrategy(BaseStrategy):
    """按再平衡日的目标组合买入，非目标持仓由引擎的 factor_rebalance 钩子卖出。"""

    def __init__(
        self,
        signals: dict[str, dict[str, dict[str, Any]]],
        targets: dict[str, set[str]],
        factor_name: str,
        top_n: int,
    ):
        super().__init__(
            f"因子轮动:{factor_name}",
            {"factor": factor_name, "top_n": top_n},
        )
        self.factor_name = factor_name
        self.top_n = top_n
        self.signals = signals
        self.targets = targets

    def calculate_indicators(self, df, realtime_caps: dict = None) -> pd.DataFrame:
        # 因子已在面板阶段算好，这里不重复计算，只原样返回引擎所需行情列。
        return df

    def select_stocks(self, df, stock_name: str = "") -> list:
        if df is None or df.empty:
            return []
        day = pd.Timestamp(df.iloc[0]["date"]).strftime("%Y-%m-%d")
        signal = self.signals.get(day, {}).get(str(stock_name))
        return [dict(signal)] if signal else []

    def target_codes(self, date) -> set[str] | None:
        """仅在再平衡日返回目标集合；其他日期返回 None，不触发换仓。"""
        key = pd.Timestamp(date).strftime("%Y-%m-%d")
        return self.targets.get(key)


__all__ = ["FactorRotationStrategy"]
