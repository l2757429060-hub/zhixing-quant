"""
Pipeline — 选股流水线架构。

每个 Stage 独立可测试，输入输出通过 PipelineContext 传递。
Strategy 文件保持不变，pipeline 只负责编排流程。

用法:
    from pipeline import Pipeline, PipelineContext
    from data_sources.context import DataContext

    ctx = PipelineContext(data=DataContext("data"))
    pipeline = Pipeline()
    result = pipeline.run(ctx)
"""
from .context import PipelineContext
from .stages import (
    DataLoadStage,
    IndicatorStage,
    StrategyStage,
    PatternStage,
    SignalStage,
    ScoreStage,
    AIReviewStage,
    OutputStage,
)
from .pipeline import Pipeline

__all__ = [
    "Pipeline", "PipelineContext",
    "DataLoadStage", "IndicatorStage", "StrategyStage",
    "PatternStage", "SignalStage", "ScoreStage",
    "AIReviewStage", "OutputStage",
]
