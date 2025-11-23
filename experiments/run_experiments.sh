#!/bin/bash
set -e

if [ -z "$1" ]; then
    echo "Usage: ./run_experiments.sh <dataset_or_group>"
    exit 1
fi

DATASET="$1"
CONFIG_DIR="configs"

# Map dataset/group → config file
case "$DATASET" in
    cora)            CONFIG="$CONFIG_DIR/config_cora_bgn.json" ;;
    citeseer)        CONFIG="$CONFIG_DIR/config_citeseer_bgn.json" ;;
    pubmed)          CONFIG="$CONFIG_DIR/config_pubmed_bgn.json" ;;
    heterophilous)   CONFIG="$CONFIG_DIR/config_hetero.json" ;;
    citation)        CONFIG="$CONFIG_DIR/config_citation.json" ;;
    ogb)             CONFIG="$CONFIG_DIR/config_ogb.json" ;;
    *)
        echo "Unknown dataset/group: $DATASET"
        exit 1
        ;;
esac

echo "Running config: $CONFIG"

python gbn.py --config "$CONFIG"

CSV="results/benchmark_results.csv"

if [ ! -f "$CSV" ]; then
    echo "Error: CSV not found at $CSV"
    exit 1
fi

python analyze_results.py --csv "$CSV" --filter "$DATASET"
