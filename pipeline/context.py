"""
PipelineContext — 流水线数据载体。

所有 Stage 通过这个 dataclass 传递数据，输入输出清晰可追踪。
"""
from dataclasses import dataclass, field
from typing import Optional, Any


@dataclass
class PipelineContext:
    """流水线上下文 — 各 Stage 之间的数据契约。

    每个 Stage 从 ctx 读取输入，将结果写回 ctx。
    这个结构确保了 Stage 之间没有隐藏的耦合。
    """

    # ── 输入 ──
    data: Any = None                # DataContext 实例（统一数据门面）
    category: str = "all"           # 选股分类过滤
    max_stocks: int = 0             # 限制数量（0=全量）
    enable_pattern: bool = True     # 是否运行 B1 模式匹配
    enable_signals: bool = True     # 是否运行信号增强
    enable_ai: bool = False         # 是否运行 AI 审核
    parallel: bool = True           # 是否并行
    min_similarity: Optional[float] = None
    lookback_days: Optional[int] = None
    # 显式标记：当前上下文使用测试/合成夹具数据（非真实全市场选股入口）。
    # 仅用于让质量/AMV 门禁跳过离线夹具路径；生产实盘入口不得置 True。
    synthetic_data: bool = False

    # ── 中间结果 ──
    stock_codes: list = field(default_factory=list)
    stock_names: dict = field(default_factory=dict)
    stock_data: dict = field(default_factory=dict)     # {code: DataFrame}
    realtime_caps: dict = field(default_factory=dict)  # {code: mcap_yi}
    strategies: dict = field(default_factory=dict)     # {name: Strategy}
    results: dict = field(default_factory=dict)        # {strategy_name: [signals]}
    indicators: dict = field(default_factory=dict)     # {code: DataFrame with indicators}

    # ── 增强 ──
    signal_matrix: Any = None       # pd.DataFrame — 信号复合评分
    matched: list = field(default_factory=list)  # B1 匹配结果
    consensus: list = field(default_factory=list)  # 协同评分结果

    # ── AI 审核 ──
    ai_review: dict = field(default_factory=dict)    # AI 审核结果
    ai_suggestions: dict = field(default_factory=dict)  # AI 建议（参数/案例库）

    # ── 统计 ──
    stats: dict = field(default_factory=dict)        # {valid, invalid, cat_counts, ...}
    errors: list = field(default_factory=list)       # 非致命错误列表
