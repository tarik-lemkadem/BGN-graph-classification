#!/usr/bin/env bash
# Quick smoke test: 2 epochs on MUTAG (1 fold) to verify everything works end-to-end
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

DGL_ENV="/mnt/e/WORKDIR/REPOs/dgl/dgl_env/bin/activate"
[ -f "$DGL_ENV" ] && source "$DGL_ENV"

python main.py \
    --dataset MUTAG \
    --hidden_dim 32 \
    --num_layers 2 \
    --epochs 2 \
    --folds 2 \
    --batch_size 16 \
    --patience 0 \
    --verbose
