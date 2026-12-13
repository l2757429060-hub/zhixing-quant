#!/usr/bin/env bash
# Watcher: monitor + auto-heal for swarm workers and overfit guard.
#
# Usage:
#   bash swarm/watcher.sh                              # watch running swarm
#   bash swarm/watcher.sh overfit Strategy1,Strategy2   # run overfit guard
#   bash swarm/watcher.sh --interval 60                 # check every 60s

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PROJECT_ROOT"

# ── Overfit Guard mode ──
if [ "${1:-}" = "overfit" ]; then
    STRATEGIES="${2:-DualMAStrategy,BowlReboundStrategy}"
    MAX_RETRIES=3
    GATES="1,2,3,4"
    STOCKS=40
    GUARD_TIMEOUT=600  # B1 Gate 2 约4-5分钟

    LOG_DIR="$PROJECT_ROOT/swarm/logs"
    mkdir -p "$LOG_DIR"
    GUARD_LOG="$LOG_DIR/guard_$(date +%Y%m%d_%H%M%S).log"

    log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$GUARD_LOG"; }

    IFS=',' read -ra STRAT_LIST <<< "$STRATEGIES"

    log "╔══════════════════════════════════════╗"
    log "║  Overfit Guard — 策略过拟合检测     ║"
    log "╠══════════════════════════════════════╣"
    log "║  策略: ${STRATEGIES}"
    log "║  门禁: Gates ${GATES}"
    log "║  样本: ${STOCKS} 只"
    log "║  最大重试: ${MAX_RETRIES}"
    log "╚══════════════════════════════════════╝"

    PROMOTED=()
    REJECTED=()

    for STRATEGY in "${STRAT_LIST[@]}"; do
        STRATEGY=$(echo "$STRATEGY" | xargs)  # trim whitespace
        log ""
        log ">>> ${STRATEGY}"

        ATTEMPT=0
        PASSED=false

        while [ $ATTEMPT -lt $MAX_RETRIES ]; do
            ATTEMPT=$((ATTEMPT + 1))

            if [ $ATTEMPT -gt 1 ]; then
                log "  [RETRY] 第 ${ATTEMPT}/${MAX_RETRIES} 次..."
            fi

            # Run overfit guard — 后台运行+超时等待，避免subprocess hang
            GUARD_LOG="$LOG_DIR/guard_${STRATEGY}_attempt${ATTEMPT}.log"
            .venv/Scripts/python swarm/overfit_guard.py \
                "$STRATEGY" --gates "$GATES" --stocks "$STOCKS" \
                > "$GUARD_LOG" 2>&1 &
            GUARD_PID=$!

            # Wait with timeout
            WAITED=0
            while kill -0 "$GUARD_PID" 2>/dev/null; do
                sleep 5
                WAITED=$((WAITED + 5))
                if [ "$WAITED" -ge "$GUARD_TIMEOUT" ]; then
                    kill "$GUARD_PID" 2>/dev/null || true
                    log "  [TIMEOUT] ${WAITED}s, 强制终止"
                    break
                fi
            done
            wait "$GUARD_PID" 2>/dev/null || true

            RESULT=$(cat "$GUARD_LOG" 2>/dev/null || echo "")

            # Parse: GATE_RESULT:2:FAIL:49:236s
            FAILED_GATES=$(echo "$RESULT" | grep -E "GATE_RESULT:[234]:FAIL" || true)
            PASSED_COUNT=$(echo "$RESULT" | grep -c "GATE_RESULT:.*:PASS" || true)

            if [ -n "$FAILED_GATES" ]; then
                log "  [REJECTED] ${STRATEGY}:"
                echo "$FAILED_GATES" | while read line; do log "    $line"; done
                REJECTED+=("$STRATEGY")
                PASSED=true   # 明确失败,不重试
                break
            elif echo "$RESULT" | grep -q "Overfit Guard:"; then
                # 正常输出且无FAIL → 全部通过
                log "  [PROMOTED] ${STRATEGY} 通过全部门禁"
                PROMOTED+=("$STRATEGY")
                PASSED=true
                break
            else
                log "  [CRASH] 进程异常, 准备重试..."
                sleep 10
            fi
        done

        if [ "$PASSED" = false ]; then
            log "  [ABANDONED] ${STRATEGY} 重试${MAX_RETRIES}次均失败, 放弃"
            REJECTED+=("$STRATEGY")
        fi
    done

    # ── Final report ──
    log ""
    log "═══════════════════════════════════════"
    log "  Overfit Guard 完成"
    log "═══════════════════════════════════════"
    log "  通过: ${#PROMOTED[@]} 个 (${PROMOTED[*]:-无})"
    log "  拒绝: ${#REJECTED[@]} 个 (${REJECTED[*]:-无})"
    log "  日志: $GUARD_LOG"
    exit 0
fi

# ── Swarm worker monitor mode (original) ──
INTERVAL=${1:-60}
if [ "$INTERVAL" = "--interval" ]; then
    INTERVAL=${2:-60}
fi

SWARM_DIR="$PROJECT_ROOT/swarm"
RESULTS_DIR="$SWARM_DIR/results"
PID_DIR="$SWARM_DIR/.pids"
LOG_DIR="$SWARM_DIR/logs"
mkdir -p "$LOG_DIR"

WATCHER_LOG="$LOG_DIR/watcher_$(date +%Y%m%d_%H%M%S).log"

log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$WATCHER_LOG"; }

# ── Detect what's running ──
detect_mode() {
    # Check configs (they're regenerated at start, more reliable)
    if ls "$SWARM_DIR/batch_configs"/param_batch_*.json 2>/dev/null | head -1 | grep -q param; then
        echo "param"
    elif ls "$SWARM_DIR/batch_configs"/batch_*.json 2>/dev/null | head -1 | grep -qv param; then
        echo "feature"
    else
        echo "unknown"
    fi
}

count_results() {
    local prefix="${1:-batch}"
    ls "$RESULTS_DIR"/${prefix}_*.json 2>/dev/null | wc -l
}

count_workers() {
    ls "$PID_DIR"/*.pid 2>/dev/null | wc -l
}

total_workers() {
    local mode=$(detect_mode)
    local prefix="batch"
    [ "$mode" = "param" ] && prefix="param_batch"

    # Count config files to know total expected
    ls "$SWARM_DIR/batch_configs"/${prefix}_*.json 2>/dev/null | wc -l
}

heal_worker() {
    local wid=$1
    local mode=$(detect_mode)

    local config_prefix="batch"
    [ "$mode" = "param" ] && config_prefix="param_batch"

    local config="$SWARM_DIR/batch_configs/${config_prefix}_$(printf '%02d' "$wid").json"
    local result="$RESULTS_DIR/${config_prefix}_$(printf '%02d' "$wid").json"

    if [ -f "$result" ]; then
        return 0  # already done
    fi

    if [ ! -f "$config" ]; then
        log "  [WARN] Worker $wid: config not found, skip"
        return 1
    fi

    log "  [HEAL] Worker $wid: restarting..."

    local run_script="swarm/run_batch.py"
    [ "$mode" = "param" ] && run_script="swarm/run_param_batch.py"

    local log_file="$SWARM_DIR/worker_$(printf '%02d' "$wid").log"

    .venv/Scripts/python "$run_script" --config "$config" >> "$log_file" 2>&1 &
    echo $! > "$PID_DIR/worker_${wid}.pid"
    log "  [HEAL] Worker $wid: new PID=$(cat "$PID_DIR/worker_${wid}.pid")"
}

log "╔══════════════════════════════════════╗"
log "║  Swarm Watcher — 自愈监控           ║"
log "╠══════════════════════════════════════╣"
log "║  Mode: $(detect_mode)"
log "║  Check every: ${INTERVAL}s"
log "╚══════════════════════════════════════╝"

TOTAL=$(total_workers)
MAX_WAIT=28800  # 8 hour max

elapsed=0
heal_count=0
while true; do
    DONE=$(count_results "batch")
    [ "$(detect_mode)" = "param" ] && DONE=$(count_results "param_batch")

    RUNNING=0; DEAD=0
    for pid_file in "$PID_DIR"/*.pid; do
        [ -f "$pid_file" ] || continue
        pid=$(cat "$pid_file" 2>/dev/null) || continue
        wid=$(basename "$pid_file" .pid | sed 's/worker_//')

        if kill -0 "$pid" 2>/dev/null; then
            RUNNING=$((RUNNING + 1))
        else
            DEAD=$((DEAD + 1))
            # Auto-heal
            heal_worker "$wid" && heal_count=$((heal_count + 1)) || true
        fi
    done

    COMPLETE=$((DONE * 100 / TOTAL))
    log "  Done: $DONE/$TOTAL (${COMPLETE}%) | Running: $RUNNING | Dead→Healed: $DEAD | Elapsed: ${elapsed}s | Heals: $heal_count"

    if [ "$DONE" -ge "$TOTAL" ]; then
        log "  All workers completed!"
        break
    fi

    if [ "$elapsed" -ge "$MAX_WAIT" ]; then
        log "  TIMEOUT after ${MAX_WAIT}s."
        break
    fi

    sleep "$INTERVAL"
    elapsed=$((elapsed + INTERVAL))
done

log "Watcher exiting. Results: $DONE/$TOTAL"
