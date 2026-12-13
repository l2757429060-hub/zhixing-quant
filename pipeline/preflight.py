"""Live selection preparation: refresh bars, validate, then classify original AMV."""
import logging

from utils.data_quality import DataQualityChecker
from utils.logger import get_logger
from pipeline.amv_gate import B1_STRATEGIES, enforce_amv_gate

logger = get_logger(__name__)


def _summary(report) -> dict:
    """报告摘要 — 只保留标量字段，避免把整份质量报告塞进事件。"""
    if not isinstance(report, dict):
        return {"report": str(report)[:300]}
    keys = ("trade_ready", "as_of", "coverage", "freshness", "anomalies",
            "checked", "total", "ok", "fail", "errors", "reason")
    out = {k: report[k] for k in keys if k in report}
    for key, value in report.items():
        if len(out) >= 12:
            break
        if key in out:
            continue
        if value is None or isinstance(value, (int, float, str, bool)):
            out[key] = value
    return out


def prepare_selection(ctx, updater=None):
    try:
        if updater is None:
            from utils.tdx_fetcher import TdxFetcher
            updater = TdxFetcher(str(ctx.data.data_dir)).daily_update

        logger.event("preflight.start", max_stocks=ctx.max_stocks or None,
                     strategies=len(ctx.strategies or {}))
        updater(max_stocks=ctx.max_stocks or None)
        ctx.stats['data_update'] = 'completed'
        logger.event("preflight.update_done", status="completed")

        report = DataQualityChecker(str(ctx.data.data_dir)).run_full_check()
        ctx.stats['data_quality'] = report
        logger.event("preflight.quality", trade_ready=report.get('trade_ready'),
                     summary=_summary(report))
        if report.get('trade_ready') is not True:
            raise ValueError('data_quality_not_ready')

        enforce_amv_gate(ctx)
        timing = ctx.stats['amv_timing']
        ctx.stats['market_regime'] = (
            'bull' if timing.get('allow_new_entries') is True
            and timing.get('status') == 'validated' else
            'bear' if timing.get('status') == 'validated' else 'unknown'
        )
        logger.event("preflight.regime", market_regime=ctx.stats['market_regime'],
                     amv_status=timing.get('status'),
                     allow_new_entries=timing.get('allow_new_entries'),
                     reason=timing.get('reason'))

        has_b1 = not ctx.strategies or bool(B1_STRATEGIES.intersection(ctx.strategies))
        # AMV is a B1 entry gate, not a global veto.  In a bear regime, mixed
        # runs continue so BrickChart/B2 can still produce signals; B1-only
        # runs fail closed before the expensive selection stages.
        if has_b1 and not (timing.get('status') == 'validated'
                           and timing.get('allow_new_entries') is True):
            has_non_b1 = bool(ctx.strategies) and any(
                name not in B1_STRATEGIES for name in ctx.strategies
            )
            if not has_non_b1:
                ctx.stats['selection_blocked_reason'] = 'amv_b1_entry_blocked'
                logger.event("preflight.blocked", level=logging.WARNING,
                             reason="amv_b1_entry_blocked",
                             market_regime=ctx.stats['market_regime'])
                return False
        logger.event("preflight.passed", market_regime=ctx.stats['market_regime'],
                     b1_only=has_b1)
        return True
    except Exception as exc:
        ctx.stats.update(trade_ready=False, market_regime='unknown',
                         selection_blocked_reason=str(exc))
        ctx.errors.append(f'selection_preflight: {exc}')
        logger.error("选股预检失败: %s", exc, exc_info=True)
        logger.event("preflight.failed", level=logging.ERROR,
                     error=f"{type(exc).__name__}: {exc}",
                     reason=ctx.stats.get('selection_blocked_reason'),
                     step="quality" if ctx.stats.get('data_update') else "update")
        return False
