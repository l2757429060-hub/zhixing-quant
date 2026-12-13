"""量化选股模型 v1（研究交付，不进每日自动回路）。

模块划分：
- config: 口径与超参（固定，不在 OOS 段调整）
- data:   数据加载、统一交易日历、可投池过滤
- features: 原始特征、横截面 rank -> z-score、标签
- fit:    岭回归闭式解（numpy，无 sklearn）
- backtest: 组合构建、成本、择时两套、绩效指标
- cli:    串起训练 -> 回测 -> 落盘产物
"""

__all__ = ["config", "data", "features", "fit", "backtest", "cli"]
