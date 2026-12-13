"""因子侧链：候选因子 → 组合 → 回测 → 概率统计 → 合格晋升。

设计原则（重要）：
- 只读复用主系统的回测引擎与复权行情（factor_discovery / backtest），
- **不修改任何原有策略文件**，侧链自己的产物全部落在 data/reports/sidechain/
  与 sidechain/ 包里；
- 只有 status=promoted 的因子才会写进 overlay.json，供选股侧显式读取，
  主策略文件的代码一行不动。
"""
from __future__ import annotations

__all__ = ["registry", "combine", "backtest", "evaluate", "overlay", "live", "report", "zhanfa"]
