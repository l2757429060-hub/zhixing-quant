"""Apply the original 0AMV timing rule to B1 signals.

The timing overlay is intentionally scoped to B1.  Other independent
strategies (for example BrickChart/B2) must remain available in an AMV bear
regime; otherwise a B1 timing signal would accidentally become a global
market veto.
"""
import logging

from utils.amv_timing import current_timing
from utils.logger import get_logger

logger = get_logger(__name__)

B1_STRATEGIES = frozenset({"BowlReboundStrategy", "B1OptimizedStrategy"})


def _has_b1(ctx):
    """Whether this pipeline invocation requested a B1 strategy."""
    # An empty strategy map is used by lightweight callers/tests that model the
    # legacy B1-only flow.  Keep that path fail-closed.
    return not ctx.strategies or bool(B1_STRATEGIES.intersection(ctx.strategies))


def enforce_amv_gate(ctx):
    try:
        timing = ctx.stats.get('amv_timing')
        if timing is None:
            timing = current_timing()
    except Exception as exc:
        # Pipeline normally isolates stage failures; this veto must fail closed.
        timing = {'status':'blocked','allow_new_entries':False,
                  'exit_required':True,'reason':str(exc),'trading_enabled':False}
    allowed = timing.get('status') == 'validated' and timing.get('allow_new_entries') is True
    ctx.stats['amv_timing'] = timing
    ctx.stats['amv_scope'] = 'B1'
    ctx.stats['amv_b1_allowed'] = allowed
    logger.event("amv.gate", status=timing.get('status'),
                 allow_new_entries=timing.get('allow_new_entries'),
                 trading_enabled=timing.get('trading_enabled'),
                 reason=timing.get('reason'),
                 amv=timing.get('amv_value') or timing.get('amv'),
                 allowed=allowed)
    if not allowed:
        filtered = {k: len(v) for k, v in ctx.results.items() if k in B1_STRATEGIES}
        ctx.stats['amv_filtered_counts'] = filtered
        # Remove only B1 outputs.  Non-B1 strategies remain actionable.
        ctx.results = {k: v for k, v in ctx.results.items() if k not in B1_STRATEGIES}
        ctx.matched = []
        ctx.stats['amv_b1_blocked'] = bool(filtered) or _has_b1(ctx)
        logger.event("amv.blocked", level=logging.WARNING, dropped=filtered,
                     remaining=sorted(ctx.results), reason=timing.get('reason'))
        # A B1-only invocation has no permissible output; mixed strategy runs
        # remain trade-ready when data quality has already passed.
        has_non_b1 = any(k not in B1_STRATEGIES for k in ctx.strategies)
        if not has_non_b1:
            ctx.stats['trade_ready'] = False
    return ctx
