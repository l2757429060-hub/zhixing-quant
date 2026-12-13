"""成本单位的单一来源（q-240）。

为什么要有这个文件：同一组数在 `hold_band` / `gap_band` / `industry_cap` /
`topn_cost_grid` / `turnover_budget` 里各写一份（有的写小数、有的写 bp），
最典型的事故是把「27.2bp/**轮买卖**」当成「每单位 Σ|Δw|」直接乘——
满仓对倒一轮的 Σ|Δw| ≈ 2，乘出来等于实收 54.4bp/轮买卖，是真实成本的 2 倍。
所以这里把两类写法的权威值写死，其余脚本一律引用，不再出现裸字面量。

口径（详见 `reports/cost_unit_bilateral_2026.md`）：

- ``BILATERAL_1TICK`` = 0.0013615：**13.615bp / 单位 Σ|Δw|**（佣金 3bp/边 + 1 tick 滑点
  10.615bp/边，卖出侧印花税另计）。满仓对倒一轮 ≈ 27.2bp/轮买卖。
- ``LEGACY_272`` = 0.00272：q-190 之前把「27.2bp/轮买卖」当「每单位 Σ|Δw|」的旧写法，
  等于实收 54.4bp/轮买卖。**只允许在「复算旧报告/与旧列对账」的分支里引用**，
  任何新结论都不许再拿它当「现状」。
- ``BASELINE_16BP`` = 0.0016：`alpha_power` 假设的 16bp/单位 Σ|Δw|，是对账用基准，不是实测值。

bp 与小数为什么各写一份、而不是互相换算：`0.00272 * 1e4 == 27.200000000000003`、
`27.2 / 1e4 == 0.0027199999999999998`，两个方向的浮点往返都不回到字面量。
各脚本落盘里写的是 ``27.2``/``13.615`` 这两个**十进制字面量**，所以 bp 侧也按字面量钉死，
并用 `tests/test_cost_units.py` 守住「两侧在 1e-12 内一致」。
"""
from __future__ import annotations

# —— 小数侧（单位成本乘子，乘在 Σ|Δw| 上）——
BILATERAL_1TICK = 0.0013615
LEGACY_272 = 0.00272
BASELINE_16BP = 0.0016

# —— bp 侧（同一口径的十进制字面量，报告里直接印这两个数）——
BILATERAL_1TICK_BP = 13.615
LEGACY_272_BP = 27.2
BASELINE_16BP_BP = 16.0


def unit_to_bp(unit_cost: float) -> float:
    """单位成本（小数）→ bp/单位 Σ|Δw|，仅用于展示，不参与回算。"""
    return unit_cost * 1e4


def bp_to_unit(cost_bp: float) -> float:
    """bp/单位 Σ|Δw| → 单位成本（小数），仅用于展示，不参与回算。"""
    return cost_bp / 1e4


__all__ = [
    "BILATERAL_1TICK",
    "LEGACY_272",
    "BASELINE_16BP",
    "BILATERAL_1TICK_BP",
    "LEGACY_272_BP",
    "BASELINE_16BP_BP",
    "unit_to_bp",
    "bp_to_unit",
]
