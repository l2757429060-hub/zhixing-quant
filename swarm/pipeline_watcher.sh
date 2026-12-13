#!/usr/bin/env bash
# Pipeline Watcher — monitor full pipeline run, auto-retry on failure, log timeline.
#
# Usage:
#   bash swarm/pipeline_watcher.sh                        # run default AI analysis
#   bash swarm/pipeline_watcher.sh --quick                 # quick mode (top 50)
#   bash swarm/pipeline_watcher.sh --skip-selection        # skip selection, AI only
#   bash swarm/pipeline_watcher.sh --max-retries 3         # max retries on failure

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PROJECT_ROOT"

MAX_RETRIES=3
RETRY_DELAY=30
EXTRA_ARGS=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --max-retries) MAX_RETRIES="$2"; shift 2 ;;
        --retry-delay) RETRY_DELAY="$2"; shift 2 ;;
        *) EXTRA_ARGS="$EXTRA_ARGS $1"; shift ;;
    esac
done

LOG_DIR="$PROJECT_ROOT/swarm/logs"
mkdir -p "$LOG_DIR"
TIMELINE="$LOG_DIR/pipeline_$(date +%Y%m%d_%H%M%S).log"

log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$TIMELINE"; }
log_stage() { echo "" | tee -a "$TIMELINE"; log "╔══ $* ══╗"; }

# ── Stage 1: Data freshness check ──
log_stage "Stage 1/4: 数据新鲜度检查"
CHECK_OUT=$(.venv/Scripts/python -c "
import sys; sys.path.insert(0,'.')
from data_sources.context import DataContext
ctx = DataContext()
fresh = ctx.check_freshness()
print(f'ready={fresh[\"ready\"]} date={fresh.get(\"reference_date\",\"?\")} issues={len(fresh.get(\"issues\",[]))}')
" 2>&1) || true
log "  $CHECK_OUT"

# ── Stage 2: Smart update (if needed) ──
if echo "$CHECK_OUT" | grep -q "ready=False"; then
    log_stage "Stage 2/4: 数据更新"
    log "  Running smart_update..."
    .venv/Scripts/python -c "
import sys; sys.path.insert(0,'.')
from main import QuantSystem
qs = QuantSystem()
qs.smart_update()
print('update done')
" 2>&1 | tee -a "$TIMELINE" || log "  [WARN] 数据更新失败，继续..."
else
    log "  数据新鲜，跳过更新"
fi

# ── Stage 3: Run main pipeline (with retry) ──
log_stage "Stage 3/4: 选股+AI分析"

PY_CMD=".venv/Scripts/python ai_selector/run_ai_analysis.py $EXTRA_ARGS"

attempt=0
while [ $attempt -lt $MAX_RETRIES ]; do
    attempt=$((attempt + 1))
    log "  Attempt $attempt/$MAX_RETRIES..."

    START_TIME=$(date +%s)

    if $PY_CMD >> "$TIMELINE" 2>&1; then
        ELAPSED=$(( $(date +%s) - START_TIME ))
        log "  [OK] Pipeline completed in ${ELAPSED}s"
        break
    else
        ELAPSED=$(( $(date +%s) - START_TIME ))
        EXIT_CODE=$?
        log "  [FAIL] Pipeline failed (exit=$EXIT_CODE, elapsed=${ELAPSED}s)"

        if [ $attempt -lt $MAX_RETRIES ]; then
            log "  Retrying in ${RETRY_DELAY}s..."
            sleep $RETRY_DELAY
        else
            log "  [FATAL] Max retries ($MAX_RETRIES) exhausted"
            log_stage "PIPELINE FAILED AFTER $MAX_RETRIES ATTEMPTS"
            exit 1
        fi
    fi
done

# ── Stage 4: Result summary ──
log_stage "Stage 4/4: 结果归档"
REPORT_DIR=$(ls -dt data/reports/ai_analysis/*/ 2>/dev/null | head -1)
if [ -n "$REPORT_DIR" ] && [ -f "$REPORT_DIR/ai_analysis.md" ]; then
    log "  [OK] 报告: $REPORT_DIR"
    log "  Lines: $(wc -l < "$REPORT_DIR/ai_analysis.md")"
else
    log "  [WARN] 未找到AI分析报告"
fi

# ── Timeline summary ──
log ""
log "╔══════════════════════════════════════╗"
log "║  Pipeline Complete                  ║"
log "╠══════════════════════════════════════╣"
log "║  Log: $TIMELINE"
log "╚══════════════════════════════════════╝"

echo ""
echo "Timeline: $TIMELINE"
