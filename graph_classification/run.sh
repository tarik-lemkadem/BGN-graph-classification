#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# Run graph classification experiments using the DGL/PyG conda environment.
# Execute this script from WSL:
#   source /mnt/e/WORKDIR/REPOs/dgl/dgl_env/bin/activate
#   bash run.sh [DATASET] [CONFIG_FILE]
# ─────────────────────────────────────────────────────────────────────────────

set -e

# Directory of this script
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Activate the environment (WSL path)
DGL_ENV="/mnt/e/WORKDIR/REPOs/dgl/dgl_env/bin/activate"
if [ -f "$DGL_ENV" ]; then
    source "$DGL_ENV"
    echo "✓ Activated: $DGL_ENV"
else
    echo "WARNING: Could not find $DGL_ENV — using current Python"
fi

# Default: run MUTAG benchmark
DATASET="${1:-MUTAG}"
CONFIG="${2:-}"

if [ -n "$CONFIG" ]; then
    echo "Running with config: $CONFIG"
    python main.py --config "$CONFIG"
else
    echo "Running dataset: $DATASET"
    python main.py --dataset "$DATASET"
fi
