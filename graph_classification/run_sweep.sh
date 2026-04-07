#!/usr/bin/env bash
# =============================================================================
# run_sweep.sh  —  Full hyperparameter sweep for RBMGraphNet
# =============================================================================
# Usage:
#   chmod +x run_sweep.sh
#   ./run_sweep.sh              # full sweep, all datasets
#   ./run_sweep.sh mutag        # MUTAG only (fastest, start here)
#   ./run_sweep.sh nci1         # NCI1 only
#   ./run_sweep.sh all          # all datasets sequentially
#
# Each sweep config expands to 144 combinations per dataset.
# Approximate runtimes on NVIDIA RTX 3070 (GPU):
#   MUTAG       ~  4 h  (fast dataset)
#   PROTEINS    ~  8 h
#   NCI1/NCI109 ~ 18 h each
#   IMDB-B/M    ~  6 h each
#   COLLAB      ~ 14 h
# =============================================================================

set -e
cd "$(dirname "$0")"

PYTHON=${PYTHON:-python3}
LOG_DIR="logs/sweep_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$LOG_DIR"

run_dataset() {
    local cfg="$1"
    local name="$2"
    echo ""
    echo "========================================================"
    echo " Starting sweep: $name"
    echo " Config : $cfg"
    echo " Log    : $LOG_DIR/${name}.log"
    echo "========================================================"
    $PYTHON main.py --config "$cfg" 2>&1 | tee "$LOG_DIR/${name}.log"
    echo ""
    echo " Done: $name"
    echo "========================================================"
}

TARGET="${1:-all}"

case "$TARGET" in
    mutag)
        run_dataset configs/sweep_mutag.json   mutag
        ;;
    proteins)
        run_dataset configs/sweep_proteins.json proteins
        ;;
    nci1)
        run_dataset configs/sweep_nci1.json    nci1
        ;;
    nci109)
        run_dataset configs/sweep_nci109.json  nci109
        ;;
    imdb)
        run_dataset configs/sweep_imdb.json    imdb
        ;;
    collab)
        run_dataset configs/sweep_collab.json  collab
        ;;
    all|*)
        # Run smallest → largest to get early signal fast
        run_dataset configs/sweep_mutag.json    mutag
        run_dataset configs/sweep_proteins.json proteins
        run_dataset configs/sweep_imdb.json     imdb
        run_dataset configs/sweep_nci1.json     nci1
        run_dataset configs/sweep_nci109.json   nci109
        run_dataset configs/sweep_collab.json   collab
        ;;
esac

echo ""
echo "========================================================"
echo " All sweeps complete. Analysing results..."
echo "========================================================"
$PYTHON analyze_sweep.py --results_dir results/ --top 20

echo ""
echo " Per-dataset best configs saved. Run:"
echo "   python analyze_sweep.py --results_dir results/sweep_mutag --top 5"
echo " to inspect individual datasets."
