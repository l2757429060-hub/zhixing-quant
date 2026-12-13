"""
双均线金叉策略 — 最简单的基准策略。
三行核心逻辑，用来对标B1的复杂度是否值得。
"""
import pandas as pd
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from strategy_lab.e01_score_ema.base_strategy import BaseStrategy


class DualMAStrategy(BaseStrategy):
    """双均线金叉死叉 — 买:快线上穿慢线 卖:快线下穿慢线"""

    def __init__(self, params=None):
        default = {"fast": 5, "slow": 20, "min_volume_ratio": 0.5}
        if params:
            default.update(params)
        super().__init__("双均线策略", default)

    def calculate_indicators(self, df, realtime_caps=None):
        result = df.copy()
        result["ma_fast"] = result["close"].rolling(self.params["fast"]).mean()
        result["ma_slow"] = result["close"].rolling(self.params["slow"]).mean()
        return result

    def select_stocks(self, df, stock_name=""):
        if df.empty or len(df) < self.params["slow"] + 1:
            return []
        latest = df.iloc[0]
        prev = df.iloc[1]

        # 过滤ST/退市
        if stock_name:
            if stock_name.startswith("ST") or stock_name.startswith("*ST"):
                return []
            for kw in ["退", "未知", "退市"]:
                if kw in stock_name:
                    return []

        # 过滤无量
        if latest.get("volume", 0) <= 0 or pd.isna(latest.get("close", 0)):
            return []

        # 金叉: 快线上穿慢线
        ma_f = latest.get("ma_fast", 0)
        ma_s = latest.get("ma_slow", 0)
        prev_f = prev.get("ma_fast", 0)
        prev_s = prev.get("ma_slow", 0)

        if ma_f <= 0 or ma_s <= 0:
            return []

        golden_cross = prev_f <= prev_s and ma_f > ma_s

        if not golden_cross:
            return []

        return [{
            "date": latest.get("date", ""),
            "close": round(float(latest["close"]), 2),
            "reasons": ["双均线金叉"],
            "category": "dual_ma",
        }]
