#!/usr/bin/env bash
# Supervisor: auto-tune hardware → spawn M workers → monitor → merge.
#
# Usage:
#   bash swarm/supervisor.sh [M|auto] [strategy] [date_range]
#   PARAM_MODE=1 bash swarm/supervisor.sh auto BowlReboundStrategy
#   PARAM_MODE=1 PARAM_GROUP=exit bash swarm/supervisor.sh 16
#
# M = "auto" or omitted → auto-detect from CPU cores & memory
# M = a number        → force that many workers
#
# Modes:
#   PARAM_MODE=0 (default): feature toggle swarm
#   PARAM_MODE=1          : parameter scan
#   PARAM_GROUP=entry|exit|all (param mode only)

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PROJECT_ROOT"

# ── Source auto-tune ──
source "$PROJECT_ROOT/swarm/auto_tune.sh"

M=${1:-auto}
STRATEGY=${2:-BowlReboundStrategy}
DATE_RANGE=${3:-"2024-01-01,2025-05-14"}
MODE=${PARAM_MODE:-0}
PARAM_GROUP=${PARAM_GROUP:-entry}

SWARM_DIR="$PROJECT_ROOT/swarm"
CONFIG_DIR="$SWARM_DIR/batch_configs"
RESULTS_DIR="$SWARM_DIR/results"
PID_DIR="$SWARM_DIR/.pids"

# ── Resolve M and per_prefix ──
if [ "$M" = "auto" ] || [ "$M" = "0" ]; then
    auto_detect "$PROJECT_ROOT"
    M=$AUTO_M
    PER_PREFIX=$AUTO_PER_PREFIX
else
    # Manual M: still auto-detect sample size for info layer
    auto_detect "$PROJECT_ROOT" > /dev/null 2>&1 || true
    PER_PREFIX=${AUTO_PER_PREFIX:-13}
fi

if [ "$MODE" = "1" ]; then
    BATCH_PREFIX="param_batch"
    GENERATE_SCRIPT="swarm/generate_param_batches.py"
    RUN_SCRIPT="swarm/run_param_batch.py"
    MODE_LABEL="Param scan ($PARAM_GROUP)"
else
    BATCH_PREFIX="batch"
    GENERATE_SCRIPT="swarm/generate_batches.py"
    RUN_SCRIPT="swarm/run_batch.py"
    MODE_LABEL="Feature toggle"
fi

echo ""
echo "============================================"
echo "  Swarm Supervisor"
echo "============================================"
echo "  Project:     $PROJECT_ROOT"
echo "  Workers:     $M  (CPU=$AUTO_CORES cores, RAM=$AUTO_MEM_MB MB)"
echo "  Stock sample: $PER_PREFIX/prefix → ~$(( PER_PREFIX * 4 )) stocks"
echo "  Strategy:    $STRATEGY"
echo "  Date range:  $DATE_RANGE"
echo "  Mode:        $MODE_LABEL"
echo "============================================"
echo ""

# ── Step 1: Generate batch configs ──
echo "[1/4] Generating batch configs..."
if [ "$MODE" = "1" ]; then
    .venv/Scripts/python "$GENERATE_SCRIPT" "$M" "$STRATEGY" "$PARAM_GROUP" "$DATE_RANGE" --per-prefix "$PER_PREFIX"
else
    .venv/Scripts/python "$GENERATE_SCRIPT" "$M" "$STRATEGY" "$DATE_RANGE" --per-prefix "$PER_PREFIX"
fi
echo ""

# ── Step 2: Clear old results & PIDs ──
echo "[2/4] Preparing results directory..."
mkdir -p "$RESULTS_DIR" "$PID_DIR"
rm -f "$RESULTS_DIR"/${BATCH_PREFIX}_*.json
rm -f "$PID_DIR"/*.pid
echo "  Cleaned $RESULTS_DIR and $PID_DIR"
echo ""

# ── Step 3: Spawn workers ──
echo "[3/4] Spawning $M workers..."

for ((i=0; i<M; i++)); do
    bid=$(printf '%02d' "$i")
    config="$CONFIG_DIR/${BATCH_PREFIX}_${bid}.json"
    log="$SWARM_DIR/worker_${bid}.log"

    echo "  [worker $bid] Starting..."

    .venv/Scripts/python "$RUN_SCRIPT" \
        --config "$config" \
        > "$log" 2>&1 &
    echo $! > "$PID_DIR/worker_${bid}.pid"
    echo "  [worker $bid] PID=$(cat "$PID_DIR/worker_${bid}.pid")"
done

echo ""
echo "  All $M workers spawned. Monitoring progress..."
echo ""

# ── Step 4: Monitor until all workers complete ──
echo "[4/4] Waiting for workers..."

check_completion() {
    local done=0
    for ((i=0; i<M; i++)); do
        local result_file="$RESULTS_DIR/${BATCH_PREFIX}_$(printf '%02d' "$i").json"
        if [ -f "$result_file" ]; then
            done=$((done + 1))
        fi
    done
    echo $done
}

POLL_INTERVAL=10
MAX_WAIT=7200  # 2 hour timeout
elapsed=0
while true; do
    done_count=$(check_completion)
    running=$((M - done_count))

    if [ "$done_count" -eq "$M" ]; then
        echo ""
        echo "  All $M workers completed!"
        break
    fi

    # Check for dead workers
    dead=0
    for ((i=0; i<M; i++)); do
        pid_file="$PID_DIR/worker_${i}.pid"
        result_file="$RESULTS_DIR/${BATCH_PREFIX}_$(printf '%02d' "$i").json"
        if [ -f "$pid_file" ] && [ ! -f "$result_file" ]; then
            pid=$(cat "$pid_file")
            if ! kill -0 "$pid" 2>/dev/null; then
                echo "  [WARN] Worker $i (PID $pid) died without producing results"
                dead=$((dead + 1))
            fi
        fi
    done

    printf "\r  Done: %d/%d | Running: %d | Dead: %d | Elapsed: %ds" \
        "$done_count" "$M" "$running" "$dead" "$elapsed"

    if [ "$elapsed" -ge "$MAX_WAIT" ]; then
        echo ""
        echo "  TIMEOUT after ${MAX_WAIT}s. Proceeding with partial results."
        break
    fi

    sleep "$POLL_INTERVAL"
    elapsed=$((elapsed + POLL_INTERVAL))
done

# ── Merge ──
echo ""
echo "============================================"
echo "  Merging results..."
echo "============================================"

# Build label for archive directory name
if [ "$MODE" = "1" ]; then
    LABEL="${STRATEGY}_${PARAM_GROUP}_scan"
else
    LABEL="${STRATEGY}_feature_toggle"
fi

.venv/Scripts/python swarm/merge.py "$RESULTS_DIR" "$LABEL" "$BATCH_PREFIX"
echo ""
echo "Final report: data/reports/swarm/${LABEL}_*/"

# ── Cleanup PIDs ──
rm -rf "$PID_DIR"
echo "Done."
