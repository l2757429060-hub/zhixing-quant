#!/usr/bin/env bash
# Package the project for distribution — clean source, no data/secrets/cache.
#
# Usage: bash scripts/package.sh
# Output: dist/a-share-quant-selector-YYYYMMDD_HHMMSS.zip

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PROJECT_ROOT"

TS=$(date +%Y%m%d_%H%M%S)
DIST_DIR="$PROJECT_ROOT/dist"
PKG_NAME="a-share-quant-selector-${TS}"
PKG_DIR="$DIST_DIR/$PKG_NAME"

echo "Packaging: $PKG_NAME"
mkdir -p "$PKG_DIR"

# ── Copy source (respect .gitignore via git if available) ──
if command -v git &>/dev/null && git rev-parse --git-dir &>/dev/null; then
    echo "  Using git archive..."
    git archive HEAD --format=tar | tar -C "$PKG_DIR" -xf -
else
    echo "  Using rsync (no git)..."
    rsync -a --exclude-from=.gitignore "$PROJECT_ROOT/" "$PKG_DIR/"
fi

# ── Remove runtime artifacts ──
echo "  Cleaning..."
rm -rf "$PKG_DIR/swarm/results" "$PKG_DIR/swarm/batch_configs" "$PKG_DIR/swarm/.pids"
rm -rf "$PKG_DIR/swarm/logs" "$PKG_DIR/swarm/worker_"*.log 2>/dev/null || true
rm -rf "$PKG_DIR/data/reports" 2>/dev/null || true
rm -rf "$PKG_DIR/logs" 2>/dev/null || true
rm -rf "$PKG_DIR/.cache" 2>/dev/null || true
rm -rf "$PKG_DIR/.claude" 2>/dev/null || true
rm -rf "$PKG_DIR/dist" 2>/dev/null || true
rm -f "$PKG_DIR/swarm/param_final_report"* 2>/dev/null || true
rm -f "$PKG_DIR/swarm/final_report"* 2>/dev/null || true
find "$PKG_DIR" -name "__pycache__" -type d -exec rm -rf {} + 2>/dev/null || true
find "$PKG_DIR" -name "*.pyc" -delete 2>/dev/null || true

# ── Keep a minimal data dir structure ──
mkdir -p "$PKG_DIR/data"

# ── Generate requirements.txt ──
echo "  Generating requirements.txt..."
.venv/Scripts/python -m pip freeze > "$PKG_DIR/requirements.txt" 2>/dev/null || \
.venv/Scripts/pip freeze > "$PKG_DIR/requirements.txt" 2>/dev/null || \
echo "# Run: pip install -r requirements.txt" > "$PKG_DIR/requirements.txt"

# ── Zip ──
cd "$DIST_DIR"
zip -r "${PKG_NAME}.zip" "$PKG_NAME" -q
echo "  Done: $DIST_DIR/${PKG_NAME}.zip"

# ── Size ──
du -sh "$DIST_DIR/${PKG_NAME}.zip"

# ── Clean temp dir ──
rm -rf "$PKG_DIR"
echo ""
echo "Send this file to the recipient:"
echo "  dist/${PKG_NAME}.zip"
