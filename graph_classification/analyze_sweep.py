"""
Sweep Result Analyser
======================
Reads result files from a results directory and prints:
  1. Ranked table of all configs (best test accuracy first)
  2. Best config per dataset
  3. Per-hyperparameter sensitivity analysis

Supports three file formats automatically:
  • history.jsonl  — master append-only log (one JSON object per line)
  • **/*.json      — individual result files with embedded config
  • **/*.json      — legacy bare result files (config inferred from filename)

Usage:
    # Read master CSV (recommended — fastest, most complete):
    python analyze_sweep.py --csv results/results.csv

    # Read master history log (JSONL):
    python analyze_sweep.py --history results/history.jsonl

    # Scan a specific sweep folder (individual JSON files):
    python analyze_sweep.py --results_dir results/sweep_mutag

    # Scan everything (all sub-dirs + history.jsonl + results.csv):
    python analyze_sweep.py --results_dir results/ --top 20

    # Filter to one dataset:
    python analyze_sweep.py --csv results/results.csv --dataset NCI1 --top 10
"""

import argparse
import csv
import glob
import json
import os
from pathlib import Path


# ─────────────────────────────────────────────────────────────────────────────
# Loaders
# ─────────────────────────────────────────────────────────────────────────────

def _row_from_entry(cfg, res, timestamp=None, elapsed=None):
    return {
        "timestamp":  timestamp or "",
        "elapsed_s":  elapsed or 0,
        "dataset":    cfg.get("dataset", "?"),
        "hidden_dim": cfg.get("hidden_dim", "?"),
        "num_layers": cfg.get("num_layers", "?"),
        "k_steps":    cfg.get("k_steps",    "?"),
        "residual":   cfg.get("residual",   "?"),
        "alpha":      cfg.get("alpha",      "?"),
        "use_jk":     cfg.get("use_jk",     "?"),
        "readout":    cfg.get("readout",    "?"),
        "dropout":    cfg.get("dropout",    "?"),
        "mean_test":  res.get("mean_test",  0.0),
        "std_test":   res.get("std_test",   0.0),
        "mean_val":   res.get("mean_val",   0.0),
        "std_val":    res.get("std_val",    0.0),
        "test_accs":  res.get("test_accs",  []),
    }


def load_history(history_path: str):
    """Load from master history.jsonl (one JSON object per line)."""
    rows = []
    if not os.path.isfile(history_path):
        return rows
    with open(history_path) as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError as e:
                print(f"  [warn] history.jsonl line {lineno} parse error: {e}")
                continue
            cfg = entry.get("config", {})
            res = entry.get("results", {})
            rows.append(_row_from_entry(
                cfg, res,
                timestamp=entry.get("timestamp", ""),
                elapsed=entry.get("elapsed_s", 0),
            ))
    return rows


def load_json_files(results_dir: str):
    """Load from individual *.json result files (skip history.jsonl)."""
    rows = []
    pattern = os.path.join(results_dir, "**", "*.json")
    files = sorted(glob.glob(pattern, recursive=True))
    for path in files:
        if "history" in os.path.basename(path):
            continue
        try:
            with open(path) as f:
                data = json.load(f)
        except Exception as e:
            print(f"  [warn] Could not read {path}: {e}")
            continue

        if "config" in data and "results" in data:
            cfg = data["config"]
            res = data["results"]
        else:
            # Legacy bare result — infer minimal config from filename
            stem = Path(path).stem
            cfg  = {"dataset": stem.split("_")[0], "_file": stem}
            res  = data

        rows.append(_row_from_entry(cfg, res))
    return rows


def load_csv(csv_path: str):
    """Load from master results.csv — all params and fold results in one file."""
    rows = []
    if not os.path.isfile(csv_path):
        return rows
    with open(csv_path, newline='') as f:
        reader = csv.DictReader(f)
        for r in reader:

            def _f(key, default=None):
                v = r.get(key, '')
                return default if v == '' else v

            # Support both old column name (fold_N) and new (test_fold_N / val_fold_N)
            n_folds = int(_f('folds', 10))
            test_accs, val_accs = [], []
            for i in range(1, n_folds + 1):
                for accs, prefix in ((test_accs, 'test_fold_'), (val_accs, 'val_fold_')):
                    raw = r.get(f'{prefix}{i}', r.get(f'fold_{i}', ''))
                    if raw != '':
                        try:
                            accs.append(float(raw))
                        except ValueError:
                            pass

            rows.append({
                'timestamp':  _f('timestamp', ''),
                'elapsed_s':  float(_f('elapsed_s', 0)),
                'dataset':    _f('dataset', '?'),
                'hidden_dim': int(_f('hidden_dim', 64)),
                'num_layers': int(_f('num_layers', 3)),
                'k_steps':    int(_f('k_steps', 1)),
                'residual':   float(_f('residual', 0.5)),
                'alpha':      float(_f('alpha', 0.1)),
                'dropout':    float(_f('dropout', 0.5)),
                'use_jk':     _f('use_jk', 'False').lower() in ('true', '1', 'yes'),
                'readout':    _f('readout', 'mean+max'),
                'mean_test':  float(_f('mean_test', 0)),
                'std_test':   float(_f('std_test', 0)),
                'mean_val':   float(_f('mean_val', 0)),
                'std_val':    float(_f('std_val', 0)),
                'test_accs':  test_accs,
                'val_accs':   val_accs,
                # raw row kept so callers can access any extra columns
                '_raw':       dict(r),
            })
    return rows


def load_results(results_dir: str):
    """Load all results: CSV first (most complete), then JSONL, then JSON files."""
    # 1. Master CSV — preferred source
    csv_path = os.path.join(results_dir, "results.csv")
    csv_rows = load_csv(csv_path)
    if csv_rows:
        print(f"  Loaded {len(csv_rows)} rows from {csv_path}")
        return csv_rows

    # 2. Master JSONL history log
    history_path = os.path.join(results_dir, "history.jsonl")
    h_rows = load_history(history_path)
    if h_rows:
        print(f"  Loaded {len(h_rows)} rows from {history_path}")
        return h_rows

    # 3. Individual JSON files (legacy / per-combo files)
    j_rows = load_json_files(results_dir)
    return j_rows


# ─────────────────────────────────────────────────────────────────────────────
# Display helpers
# ─────────────────────────────────────────────────────────────────────────────

def print_table(rows, top=20):
    rows = sorted(rows, key=lambda r: r["mean_test"], reverse=True)[:top]
    header = (
        f"{'#':<4} {'Dataset':<12} {'d':>5} {'L':>3} {'k':>3} "
        f"{'res':>5} {'α':>5} {'JK':>4} {'readout':>8}  "
        f"{'Val%':>10} {'Test%':>12}"
    )
    sep = "─" * len(header)
    print("\n" + "=" * len(header))
    print(header)
    print(sep)
    for i, r in enumerate(rows, 1):
        jk = "yes" if r["use_jk"] else "no"
        print(
            f"{i:<4} {str(r['dataset']):<12} {str(r['hidden_dim']):>5} "
            f"{str(r['num_layers']):>3} {str(r['k_steps']):>3} "
            f"{str(r['residual']):>5} {str(r['alpha']):>5} {jk:>4} "
            f"{str(r['readout']):>8}  "
            f"{r['mean_val']*100:5.1f}±{r['std_val']*100:4.1f}  "
            f"{r['mean_test']*100:5.1f}±{r['std_test']*100:4.1f}"
        )
    print("=" * len(header))


def best_per_dataset(rows):
    from collections import defaultdict
    by_ds = defaultdict(list)
    for r in rows:
        by_ds[r["dataset"]].append(r)

    print("\n  BEST CONFIG PER DATASET")
    print("  " + "─" * 90)
    for ds in sorted(by_ds):
        best = max(by_ds[ds], key=lambda r: r["mean_test"])
        jk = "yes" if best["use_jk"] else "no"
        print(
            f"  {ds:<14}  {best['mean_test']*100:.2f} ± {best['std_test']*100:.2f}%"
            f"   d={best['hidden_dim']} L={best['num_layers']} k={best['k_steps']}"
            f" res={best['residual']} α={best['alpha']} JK={jk}"
            f" readout={best['readout']}"
        )
    print()


def sensitivity(rows, param):
    """Average test accuracy grouped by a single hyperparameter value."""
    from collections import defaultdict
    groups = defaultdict(list)
    for r in rows:
        groups[r[param]].append(r["mean_test"])
    if not groups:
        return
    print(f"\n  Sensitivity — {param}:")
    for val, accs in sorted(groups.items(), key=lambda x: -sum(x[1]) / len(x[1])):
        avg = sum(accs) / len(accs) * 100
        best = max(accs) * 100
        print(f"    {str(val):<10}  avg={avg:5.2f}%  best={best:5.2f}%  (n={len(accs)})")


def history_summary(rows):
    """Show progress of the sweep over time."""
    if not any(r["timestamp"] for r in rows):
        return
    timed = [r for r in rows if r["timestamp"]]
    timed.sort(key=lambda r: r["timestamp"])
    print(f"\n  HISTORY SUMMARY  ({len(timed)} runs recorded)")
    print("  " + "─" * 70)
    # Group into buckets of 10
    chunk = max(1, len(timed) // 10)
    for i in range(0, len(timed), chunk):
        batch = timed[i:i+chunk]
        best  = max(batch, key=lambda r: r["mean_test"])
        ts    = batch[0]["timestamp"][:16].replace("T", " ")
        print(
            f"  runs {i+1:>4}–{min(i+len(batch), len(timed)):<4}  "
            f"started {ts}  "
            f"best in batch: {best['dataset']} {best['mean_test']*100:.2f}%"
        )


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", default="results",
                        help="Directory to scan for results.csv / history.jsonl / JSON files.")
    parser.add_argument("--csv",     default=None,
                        help="Path to a specific results.csv file (fastest, most complete).")
    parser.add_argument("--history", default=None,
                        help="Path to a specific history.jsonl file.")
    parser.add_argument("--top",     type=int, default=20,
                        help="Show top-N configs in the ranked table.")
    parser.add_argument("--dataset", default=None,
                        help="Filter results to a single dataset (e.g. NCI1).")
    args = parser.parse_args()

    if args.csv:
        rows = load_csv(args.csv)
        print(f"\nLoaded {len(rows)} rows from '{args.csv}'")
    elif args.history:
        rows = load_history(args.history)
        print(f"\nLoaded {len(rows)} entries from '{args.history}'")
    else:
        rows = load_results(args.results_dir)
        print(f"\nLoaded {len(rows)} result(s) from '{args.results_dir}'")

    if args.dataset:
        rows = [r for r in rows if str(r["dataset"]).upper() == args.dataset.upper()]
        print(f"Filtered to dataset '{args.dataset}': {len(rows)} result(s)")

    if not rows:
        print("No results found. Nothing to display.")
        return

    print_table(rows, top=args.top)
    best_per_dataset(rows)
    history_summary(rows)

    for param in ["hidden_dim", "num_layers", "k_steps", "residual",
                  "alpha", "use_jk", "readout", "dropout"]:
        sensitivity(rows, param)


if __name__ == "__main__":
    main()
