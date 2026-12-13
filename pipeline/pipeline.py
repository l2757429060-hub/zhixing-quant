"""
Pipeline — 选股流水线编排器。

将 8 个 Stage 串成完整流水线，支持：
  - 按需跳过 Stage（enable_* 标志）
  - Stage 级别错误隔离（一个失败不影响后续）
  - 运行时间统计
  - 可扩展：新 Stage 只需实现 Stage 基类并加入列表
"""
import logging
import time

from utils.logger import get_logger, run_scope

from .context import PipelineContext
from .stages import (
    Stage,
    DataLoadStage,
    IndicatorStage,
    StrategyStage,
    PatternStage,
    SignalStage,
    ScoreStage,
    AIReviewStage,
    OutputStage,
)

logger = get_logger(__name__)


def _snapshot(ctx: PipelineContext) -> dict:
    """上下文快照 — 事件里用它看清每个 Stage 到底推进了多少数据。"""
    signal_count = sum(len(v) for v in (ctx.results or {}).values())
    return {
        "codes": len(ctx.stock_codes or []),
        "loaded": len(ctx.stock_data or {}),
        "names": len(ctx.stock_names or {}),
        "caps": len(ctx.realtime_caps or {}),
        "signals": signal_count,
        "matched": len(ctx.matched or []),
        "consensus": len(ctx.consensus or []),
        "ai_review": len(ctx.ai_review or {}),
        "errors": len(ctx.errors or []),
    }


class Pipeline:
    """选股流水线 — 纯编排，不含任何策略逻辑。"""

    def __init__(self):
        self.stages: list[Stage] = []
        self._timings: dict = {}

    def add_stage(self, stage: Stage) -> "Pipeline":
        """添加一个 Stage 到流水线末尾。"""
        self.stages.append(stage)
        return self

    def run(self, ctx: PipelineContext) -> PipelineContext:
        """按顺序执行所有 Stage。"""
        if not self.stages:
            self._build_default()

        total_stages = len(self.stages)
        logger.info(f"流水线启动 — {total_stages} 个 Stage")
        logger.event("pipeline.start", stages=[s.name for s in self.stages],
                     category=ctx.category, max_stocks=ctx.max_stocks,
                     parallel=ctx.parallel, ai=ctx.enable_ai, signals=ctx.enable_signals)
        ctx.errors = []

        for index, stage in enumerate(self.stages, start=1):
            t0 = time.time()
            before = _snapshot(ctx)
            logger.event("stage.start", level=logging.DEBUG, stage=stage.name,
                         index=f"{index}/{total_stages}")
            try:
                ctx = stage.run(ctx)
                status = "ok"
            except Exception as e:
                status = "error"
                ctx.errors.append(f"Stage [{stage.name}] 异常: {e}")
                logger.error(f"Stage [{stage.name}] 失败: {e}", exc_info=True)
                logger.event("stage.error", level=logging.ERROR, stage=stage.name,
                             index=f"{index}/{total_stages}", error=f"{type(e).__name__}: {e}",
                             exc_info=True)
                # 继续执行后续 Stage（错误隔离）
            elapsed = time.time() - t0
            self._timings[stage.name] = round(elapsed, 2)
            after = _snapshot(ctx)
            logger.event("stage.end", stage=stage.name, index=f"{index}/{total_stages}",
                         status=status, duration_ms=round(elapsed * 1000, 1),
                         before=before, after=after)

        # 汇总
        total = sum(self._timings.values())
        ctx.stats['pipeline_timing'] = self._timings
        ctx.stats['pipeline_total'] = round(total, 1)
        ctx.stats['error_count'] = len(ctx.errors)

        logger.info(
            f"流水线完成 — 总耗时 {total:.1f}s "
            f"({' → '.join(f'{k}:{v}s' for k,v in self._timings.items())})"
        )
        logger.event("pipeline.end", duration_ms=round(total * 1000, 1),
                     timings=self._timings, snapshot=_snapshot(ctx),
                     categories=ctx.stats.get('cat_counts', {}),
                     market_regime=ctx.stats.get('market_regime'))
        if ctx.errors:
            logger.warning(f"流水线错误 ({len(ctx.errors)}):")
            for err in ctx.errors:
                logger.warning(f"  - {err}")
            logger.event("pipeline.errors", level=logging.WARNING, errors=ctx.errors)

        return ctx

    def _build_default(self):
        """构建默认的 8 阶段流水线。"""
        self.stages = [
            DataLoadStage(),
            IndicatorStage(),
            StrategyStage(),
            PatternStage(),
            SignalStage(),
            AIReviewStage(),
            ScoreStage(),
            OutputStage(),
        ]


def run_selection(
    data_dir: str = "data",
    category: str = "all",
    max_stocks: int = 0,
    enable_ai: bool = False,
    enable_signals: bool = True,
    parallel: bool = True,
    strategies: dict = None,
    data_context=None,
    min_similarity=None,
    lookback_days=None,
    updater=None,
    synthetic_data: bool = False,
) -> PipelineContext:
    """一键执行完整选股流水线。

    Args:
        data_dir: 数据目录（仅在 data_context 为 None 时使用）
        category: 分类过滤
        max_stocks: 限制数量
        enable_ai: 启用 AI 审核
        enable_signals: 启用信号增强
        parallel: 并行处理
        strategies: 预加载的策略字典 {name: Strategy}
        data_context: 外部注入的 DataContext（禁止内部私建，确保数据链路唯一）

    Returns:
        PipelineContext 包含所有中间结果和最终输出
    """
    from data_sources.context import DataContext

    with run_scope("selection", category=category, max_stocks=max_stocks,
                   strategies=sorted(strategies) if strategies else [],
                   ai=enable_ai, signals=enable_signals, parallel=parallel):
        # 数据链路唯一入口：外部注入优先，禁止内部旁路
        dc = data_context if data_context is not None else DataContext(data_dir)
        ctx = PipelineContext(
            data=dc,
            category=category,
            max_stocks=max_stocks,
            enable_ai=enable_ai,
            enable_signals=enable_signals,
            parallel=parallel,
            strategies=strategies or {},
            min_similarity=min_similarity,
            lookback_days=lookback_days,
        )
        ctx.synthetic_data = synthetic_data

        from .preflight import prepare_selection
        import os as _os
        skip_guards = (_os.environ.get('SELECTION_SKIP_GUARDS') == '1'
                       or ctx.synthetic_data)
        if skip_guards:
            # 样本/离线夹具模式：跳过全市场覆盖率与 AMV 门禁。
            # 生产/实盘入口不得置 synthetic_data，也不得打开该环境变量，
            # 否则信号不受数据质量与择时保护。
            reason = ('synthetic_fixture' if ctx.synthetic_data
                      else 'SELECTION_SKIP_GUARDS=1')
            logger.warning('跳过数据质量与AMV门禁（%s）', reason)
            logger.event("guards.skipped", level=logging.WARNING, reason=reason)
            ctx.stats['guards_skipped'] = True
        elif not prepare_selection(ctx, updater=updater):
            logger.warning('选股提前结束: 多空区间=%s, 原因=%s',
                           ctx.stats.get('market_regime'),
                           ctx.stats.get('selection_blocked_reason', 'AMV禁止新增买入'))
            logger.event("selection.aborted", level=logging.WARNING,
                         market_regime=ctx.stats.get('market_regime'),
                         reason=ctx.stats.get('selection_blocked_reason'),
                         stats={k: v for k, v in ctx.stats.items()
                                if k in ('data_update', 'trade_ready', 'amv_timing')})
            return ctx
        pipeline = Pipeline()
        return pipeline.run(ctx)
