# -*- coding: utf-8 -*-
"""模型 v1 口径与固定超参。

所有阈值按任务规格写死；本文件不含任何在 2025-01 之后回头调整过的参数。
"""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = PROJECT_ROOT

# 板块目录：00=深主板/中小板, 30=创业板, 60=沪主板, 68=科创板
BOARDS = ("00", "30", "60", "68")

# ── 可投池过滤 ──────────────────────────────────────────────
MIN_BARS = 250            # 上市/历史交易日数下限（该日之前该股已有 K 线数）
MIN_CLOSE = 2.0           # 收盘价下限（元）
MIN_AMT20 = 5.0e7         # 20 日均成交额下限（元，5000 万）
# 数据中无 ST 标记字段，ST 无法剔除，报告中如实声明“未剔除 ST”。

# ── 模型 ─────────────────────────────────────────────────────
TRAIN_MONTHS = 36         # 滚动训练窗（月），保持不改，不缩短到 24
LAMBDA = 1.0              # 岭回归固定正则系数
TOP_N = 50                # 组合持仓数
HOLD_DAYS = 20            # 持有交易日（与标签 horizon 一致）

# ── 成本 ─────────────────────────────────────────────────────
COMMISSION = 0.0003       # 佣金万三，每边
SLIPPAGE_TICK = 0.01      # 每边 1 个 tick 价位（元），滑点 = tick/close

# ── 时间分段（防自欺）────────────────────────────────────────
# 数据最早 2020-04-30；36 个月滚动后第一次可预测月份为 2023-05。
# 参数选择实际落在 2023-05 ~ 2024-12；2025-01 ~ 2026-12 仅做最终检验。
VAL_START = "2023-05-01"
OOS_START = "2025-01-01"
DATA_START = "2020-04-30"

# 排序进入模型的特征（10 个）
RANK_FEATURES = [
    "mom_20", "mom_60", "rev_5", "vol_20",
    "turn_5", "turn_ratio", "amt_log", "cap_log",
    "dist_high", "atr_pct",
]
# 仅用于择时、不进排序的市场特征
TIMING_FEATURE = "amv_chg20"

REPORT_NAME = "model_v1_2026.md"
COEF_CSV = "model_v1_coefficients.csv"
METRICS_JSON = "model_v1_metrics.json"
