#!/usr/bin/env bash
# Auto-tune: detect hardware → optimal swarm parameters
# Source this file:  source swarm/auto_tune.sh
# Or run directly:   bash swarm/auto_tune.sh

auto_detect() {
    local project_root="${1:-.}"

    # ── CPU cores ──
    local cores=8
    if command -v nproc &>/dev/null; then
        cores=$(nproc 2>/dev/null) || cores=8
    elif [ -f /proc/cpuinfo ]; then
        cores=$(grep -c ^processor /proc/cpuinfo 2>/dev/null) || cores=8
    elif command -v sysctl &>/dev/null; then
        cores=$(sysctl -n hw.ncpu 2>/dev/null) || cores=8
    elif command -v wmic &>/dev/null; then
        cores=$(wmic cpu get NumberOfLogicalProcessors 2>/dev/null | grep -E '^[0-9]+' | head -1) || cores=8
    fi
    cores=$((cores + 0))  # ensure integer

    # ── Memory (MB) ──
    local mem_mb=8192
    if [ -f /proc/meminfo ]; then
        mem_mb=$(awk '/MemTotal/ {printf "%d", $2/1024}' /proc/meminfo 2>/dev/null) || mem_mb=8192
    elif command -v sysctl &>/dev/null; then
        local mem_bytes
        mem_bytes=$(sysctl -n hw.memsize 2>/dev/null) || true
        if [ -n "$mem_bytes" ] && [ "$mem_bytes" -gt 0 ] 2>/dev/null; then
            mem_mb=$(( mem_bytes / 1024 / 1024 ))
        fi
    elif command -v wmic &>/dev/null; then
        local mem_bytes
        mem_bytes=$(wmic computersystem get TotalPhysicalMemory 2>/dev/null | grep -E '^[0-9]+' | head -1) || true
        if [ -n "$mem_bytes" ] && [ "$mem_bytes" -gt 0 ] 2>/dev/null; then
            mem_mb=$(( mem_bytes / 1024 / 1024 ))
        fi
    fi

    # ── Workers: cores - 1, memory-limited ──
    # Reserve 1.5GB system + 200MB per worker
    local max_by_mem=$(( (mem_mb - 1536) / 200 ))
    [ $max_by_mem -lt 2 ] && max_by_mem=2
    local workers=$(( cores - 1 ))
    [ $workers -lt 2 ] && workers=2
    [ $workers -gt $max_by_mem ] && workers=$max_by_mem
    [ $workers -gt 32 ] && workers=32  # diminishing returns beyond 32

    # ── Stock sample size ──
    local stock_count=5000
    local names_file="$project_root/data/stock_names.json"
    if [ -f "$names_file" ]; then
        # Try .venv python first (handles encoding), then system python
        local py
        if [ -f "$project_root/.venv/Scripts/python" ]; then
            py="$project_root/.venv/Scripts/python"
        elif [ -f "$project_root/.venv/Scripts/python.exe" ]; then
            py="$project_root/.venv/Scripts/python.exe"
        else
            py="python"
        fi
        stock_count=$("$py" -c "
import json, sys
with open('$names_file', 'r', encoding='utf-8') as f:
    print(len(json.load(f)))
" 2>/dev/null) || stock_count=5000
    fi
    stock_count=$((stock_count + 0))  # ensure integer

    # Per-prefix: ~20% of available, distributed across 4 prefixes
    local per_prefix=$(( stock_count * 20 / 100 / 4 ))
    [ $per_prefix -lt 8 ] && per_prefix=8
    [ $per_prefix -gt 40 ] && per_prefix=40  # cap: 160 stocks total max
    local total_sample=$(( per_prefix * 4 ))

    # ── Export ──
    AUTO_M=$workers
    AUTO_PER_PREFIX=$per_prefix
    AUTO_CORES=$cores
    AUTO_MEM_MB=$mem_mb
    AUTO_STOCK_TOTAL=$stock_count
    AUTO_SAMPLE_TOTAL=$total_sample

    echo "╔══════════════════════════════════════╗"
    echo "║  Swarm Auto-Tune                    ║"
    echo "╠══════════════════════════════════════╣"
    printf "║  CPU: %-3d cores    Memory: %-4d MB ║\n" "$cores" "$mem_mb"
    printf "║  Stock pool: %-5d   Sample: %-4d    ║\n" "$stock_count" "$total_sample"
    printf "║  Workers: %-2d       Per-prefix: %-2d  ║\n" "$workers" "$per_prefix"
    echo "╚══════════════════════════════════════╝"
}

# If run directly (not sourced), print values
if [ "${BASH_SOURCE[0]}" = "$0" ]; then
    auto_detect "${1:-.}"
    echo ""
    echo "AUTO_M=$AUTO_M"
    echo "AUTO_PER_PREFIX=$AUTO_PER_PREFIX"
    echo "AUTO_CORES=$AUTO_CORES"
    echo "AUTO_MEM_MB=$AUTO_MEM_MB"
fi
