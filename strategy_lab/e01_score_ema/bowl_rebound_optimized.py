"""B1兼容入口：共用普通B1硬门禁，历史调优收益不适用于当前规则。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from strategy_lab.e01_score_ema.bowl_rebound import BowlReboundStrategy


class B1OptimizedStrategy(BowlReboundStrategy):
    """保留名称兼容存档，选股条件与普通B1一致。"""

    def __init__(self, params=None):
        super().__init__(params=params)
        self.name = "B1动态调优"

        # 兼容显示字段；硬门禁不可通过旧因子开关绕过。
        self.params["features"] = {
            "macd_filter": True,
            "trend_check": True,
            "j_check": True,
            "volume_surge": True,
            "max_vol_filter": False,
            "category_filter": True,
        }
