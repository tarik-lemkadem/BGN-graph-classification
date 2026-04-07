"""
Graph Classification — Main Entry Point
=========================================
Run 10-fold cross-validation on any TU benchmark dataset using RBMGraphNet.

Usage examples
--------------
# Single dataset, default settings:
    python main.py --dataset MUTAG

# Custom config file:
    python main.py --config configs/mutag.json

# Override specific params at CLI:
    python main.py --dataset PROTEINS --hidden_dim 128 --num_layers 4 --epochs 300

# Multiple datasets in sequence:
    python main.py --dataset MUTAG PROTEINS NCI1 --epochs 200

Run `python main.py --help` for all options.
"""

import argparse
import csv
import itertools
import json
import os
import sys
import time
import datetime
from typing import Any, Dict, List

import torch

# ── Import from graph_classification package ─────────────────────────────────
from graph_datasets import get_graph_dataset
from model         import get_graph_model
from train         import run_cv


# ─────────────────────────────────────────────────────────────────────────────
# Argument parser
# ─────────────────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description='RBMGraphNet — graph classification benchmarks'
    )

    # ── Experiment source ────────────────────────────────────────────────
    p.add_argument('--config', type=str, default=None,
                   help='Path to a JSON config file (overrides CLI defaults).')
    p.add_argument('--dataset', type=str, nargs='+', default=['MUTAG'],
                   help='Dataset name(s) to benchmark (e.g. MUTAG PROTEINS NCI1).')

    # ── Model hyper-parameters ───────────────────────────────────────────
    p.add_argument('--model',           type=str,   default='RBMGraphNet')
    p.add_argument('--hidden_dim',      type=int,   default=64)
    p.add_argument('--num_layers',      type=int,   default=3)
    p.add_argument('--readout',         type=str,   default='mean+max',
                   choices=['mean', 'sum', 'max', 'mean+max'])
    p.add_argument('--dropout',         type=float, default=0.5)
    p.add_argument('--k_steps',         type=int,   default=1,
                   help='Gibbs steps for CD-k.')
    p.add_argument('--alpha',           type=float, default=0.1,
                   help='Self-loop weight in neighbour aggregation.')
    p.add_argument('--residual',        type=float, default=0.5,
                   help='Residual weight blending x and aggregated x.')
    p.add_argument('--forward_sampling',  type=str, default='gumbel_softmax')
    p.add_argument('--backward_sampling', type=str, default='sigmoid')
    p.add_argument('--use_jk',          action='store_true',
                   help='Enable Jumping Knowledge concatenation.')

    # ── Training hyper-parameters ────────────────────────────────────────
    p.add_argument('--folds',        type=int,   default=10)
    p.add_argument('--epochs',       type=int,   default=200)
    p.add_argument('--batch_size',   type=int,   default=32)
    p.add_argument('--lr',           type=float, default=1e-3)
    p.add_argument('--weight_decay', type=float, default=1e-4)
    p.add_argument('--patience',     type=int,   default=50,
                   help='Early-stopping patience (0 = disabled).')
    p.add_argument('--lr_schedule',  action='store_true', default=True)
    p.add_argument('--seed',         type=int,   default=42)

    # ── Output ───────────────────────────────────────────────────────────
    p.add_argument('--log_dir',      type=str,   default='runs_graph',
                   help='TensorBoard log directory (None to disable).')
    p.add_argument('--results_dir',  type=str,   default='results',
                   help='Directory to save JSON result files.')
    p.add_argument('--verbose',      action='store_true', default=True)

    return p


# ─────────────────────────────────────────────────────────────────────────────
# Config file loading + parameter-grid expansion
# ─────────────────────────────────────────────────────────────────────────────

def load_config(path: str) -> Dict[str, Any]:
    with open(path) as f:
        return json.load(f)


def expand_grid(cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Expand list-valued fields into a full Cartesian product.
    Scalar fields are kept fixed across all combinations.
    """
    sweep = {k: v for k, v in cfg.items() if isinstance(v, list)}
    fixed = {k: v for k, v in cfg.items() if not isinstance(v, list)}

    if not sweep:
        return [cfg]

    keys = sorted(sweep)
    combos = list(itertools.product(*[sweep[k] for k in keys]))
    return [{**fixed, **dict(zip(keys, combo))} for combo in combos]


# ─────────────────────────────────────────────────────────────────────────────
# Run one experiment configuration
# ─────────────────────────────────────────────────────────────────────────────

def run_experiment(cfg: Dict[str, Any]):
    ds_name = cfg['dataset']
    print(f"\n{'#' * 65}")
    print(f"  Dataset  : {ds_name}")
    print(f"  Model    : {cfg.get('model', 'RBMGraphNet')}")
    for k, v in sorted(cfg.items()):
        if k not in ('dataset', 'model'):
            print(f"  {k:<18}: {v}")
    print(f"{'#' * 65}\n")

    # Load dataset
    dataset = get_graph_dataset(ds_name)

    # Build model factory (one fresh model per fold)
    def model_factory(_fold_idx):
        return get_graph_model(
            cfg.get('model', 'RBMGraphNet'),
            dataset,
            hidden_dim=cfg.get('hidden_dim', 64),
            num_layers=cfg.get('num_layers', 3),
            readout=cfg.get('readout', 'mean+max'),
            dropout=cfg.get('dropout', 0.5),
            k_steps=cfg.get('k_steps', 1),
            alpha=cfg.get('alpha', 0.1),
            residual=cfg.get('residual', 0.5),
            forward_sampling=cfg.get('forward_sampling', 'gumbel_softmax'),
            backward_sampling=cfg.get('backward_sampling', 'sigmoid'),
            use_jk=cfg.get('use_jk', False),
        )

    # Results output path — full tag encodes every hyperparameter so
    # different configs never share the same file name.
    results_file = None
    if cfg.get('results_dir'):
        os.makedirs(cfg['results_dir'], exist_ok=True)
        jk_flag = "jk" if cfg.get('use_jk', False) else "nojk"
        tag = (
            f"{ds_name}"
            f"_h{cfg.get('hidden_dim', 64)}"
            f"_L{cfg.get('num_layers', 3)}"
            f"_k{cfg.get('k_steps', 1)}"
            f"_r{str(cfg.get('residual', 0.5)).replace('.', '')}"
            f"_a{str(cfg.get('alpha', 0.1)).replace('.', '')}"
            f"_{jk_flag}"
            f"_do{str(cfg.get('dropout', 0.5)).replace('.', '')}"
            f"_{cfg.get('readout', 'mean+max').replace('+', '')}"
        )
        # Add timestamp so re-runs never overwrite previous results
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        results_file = os.path.join(cfg['results_dir'], f"{tag}__{ts}.json")

    start = time.time()
    results = run_cv(
        dataset=dataset,
        model_factory=model_factory,
        folds=cfg.get('folds', 10),
        batch_size=cfg.get('batch_size', 32),
        epochs=cfg.get('epochs', 200),
        lr=cfg.get('lr', 1e-3),
        weight_decay=cfg.get('weight_decay', 1e-4),
        patience=cfg.get('patience', 50),
        lr_schedule=cfg.get('lr_schedule', True),
        seed=cfg.get('seed', 42),
        log_dir=cfg.get('log_dir', None),
        results_file=results_file,
        verbose=cfg.get('verbose', True),
    )

    elapsed = time.time() - start
    print(f"\n  Completed in {elapsed / 60:.1f} min")
    print(f"  Test accuracy: {results['mean_test'] * 100:.2f} ± "
          f"{results['std_test'] * 100:.2f} %\n")

    # ── Append to master history file (one JSON object per line = JSONL) ──
    if cfg.get('results_dir'):
        history_dir = os.path.dirname(cfg['results_dir'].rstrip('/'))
        if not history_dir:
            history_dir = '.'
        history_path = os.path.join(cfg['results_dir'], '..', 'history.jsonl')
        history_path = os.path.normpath(history_path)
        entry = {
            'timestamp':  datetime.datetime.now().isoformat(),
            'elapsed_s':  round(elapsed, 1),
            'config':     cfg,
            'results': {
                'mean_test': results['mean_test'],
                'std_test':  results['std_test'],
                'mean_val':  results['mean_val'],
                'std_val':   results['std_val'],
                'test_accs': results['test_accs'],
                'val_accs':  results['val_accs'],
            },
        }
        with open(history_path, 'a') as hf:
            hf.write(json.dumps(entry) + '\n')
        print(f"  History appended → {history_path}")

        # ── Append to master CSV (one row per run, all params + results) ──
        csv_path = os.path.normpath(
            os.path.join(cfg['results_dir'], '..', 'results.csv')
        )
        n_folds = cfg.get('folds', 10)
        csv_columns = [
            'timestamp', 'elapsed_s',
            # hyperparameters
            'dataset', 'model', 'hidden_dim', 'num_layers', 'k_steps',
            'residual', 'alpha', 'dropout', 'use_jk', 'readout',
            'forward_sampling', 'backward_sampling',
            # training settings
            'folds', 'epochs', 'batch_size', 'lr', 'weight_decay',
            'patience', 'lr_schedule', 'seed',
            # aggregate results
            'mean_val', 'std_val', 'mean_test', 'std_test',
            # per-fold val accuracies
            *[f'val_fold_{i}' for i in range(1, n_folds + 1)],
            # per-fold test accuracies
            *[f'test_fold_{i}' for i in range(1, n_folds + 1)],
        ]
        write_header = not os.path.isfile(csv_path)
        val_accs  = results.get('val_accs',  [])
        test_accs = results.get('test_accs', [])
        csv_row = {
            'timestamp':          entry['timestamp'],
            'elapsed_s':          round(elapsed, 1),
            'dataset':            cfg.get('dataset', ''),
            'model':              cfg.get('model', 'RBMGraphNet'),
            'hidden_dim':         cfg.get('hidden_dim', 64),
            'num_layers':         cfg.get('num_layers', 3),
            'k_steps':            cfg.get('k_steps', 1),
            'residual':           cfg.get('residual', 0.5),
            'alpha':              cfg.get('alpha', 0.1),
            'dropout':            cfg.get('dropout', 0.5),
            'use_jk':             cfg.get('use_jk', False),
            'readout':            cfg.get('readout', 'mean+max'),
            'forward_sampling':   cfg.get('forward_sampling', 'gumbel_softmax'),
            'backward_sampling':  cfg.get('backward_sampling', 'sigmoid'),
            'folds':              n_folds,
            'epochs':             cfg.get('epochs', 200),
            'batch_size':         cfg.get('batch_size', 32),
            'lr':                 cfg.get('lr', 1e-3),
            'weight_decay':       cfg.get('weight_decay', 1e-4),
            'patience':           cfg.get('patience', 50),
            'lr_schedule':        cfg.get('lr_schedule', True),
            'seed':               cfg.get('seed', 42),
            'mean_val':           round(results['mean_val'],  6),
            'std_val':            round(results['std_val'],   6),
            'mean_test':          round(results['mean_test'], 6),
            'std_test':           round(results['std_test'],  6),
        }
        # all val folds
        for i in range(1, n_folds + 1):
            csv_row[f'val_fold_{i}'] = round(val_accs[i - 1], 6) if i - 1 < len(val_accs) else ''
        # all test folds
        for i in range(1, n_folds + 1):
            csv_row[f'test_fold_{i}'] = round(test_accs[i - 1], 6) if i - 1 < len(test_accs) else ''

        with open(csv_path, 'a', newline='') as cf:
            writer = csv.DictWriter(cf, fieldnames=csv_columns)
            if write_header:
                writer.writeheader()
            writer.writerow(csv_row)
        print(f"  CSV appended      → {csv_path}")

    return results


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = build_parser()
    args   = parser.parse_args()

    # ── Load config file if provided ──────────────────────────────────────
    if args.config:
        base_cfg = load_config(args.config)
        configs  = expand_grid(base_cfg)
    else:
        # Build config(s) from CLI arguments
        base_cfg = vars(args).copy()
        datasets = base_cfg.pop('dataset')
        configs  = [
            {**base_cfg, 'dataset': ds}
            for ds in datasets
        ]

    print(f"\n{'=' * 65}")
    print(f"  RBMGraphNet — Graph Classification Benchmark Runner")
    print(f"  Total experiments : {len(configs)}")
    print(f"  Device            : {torch.device('cuda' if torch.cuda.is_available() else 'cpu')}")
    print(f"{'=' * 65}\n")

    all_results = {}
    for i, cfg in enumerate(configs, 1):
        print(f"\n[Experiment {i}/{len(configs)}]")
        results = run_experiment(cfg)
        key = f"{cfg.get('dataset', 'unknown')}_{i}"
        all_results[key] = {
            'config':  cfg,
            'results': results,
        }

    # ── Summary table ─────────────────────────────────────────────────────
    print(f"\n{'=' * 65}")
    print(f"  SUMMARY")
    print(f"{'=' * 65}")
    print(f"  {'Dataset':<20} {'Test Acc (mean±std)':<25} {'Val Acc'}")
    print(f"  {'─' * 60}")
    for key, entry in all_results.items():
        ds  = entry['config'].get('dataset', '')
        r   = entry['results']
        print(f"  {ds:<20} {r['mean_test']*100:.2f} ± {r['std_test']*100:.2f} %"
              f"           {r['mean_val']*100:.2f} ± {r['std_val']*100:.2f} %")
    print(f"{'=' * 65}\n")


if __name__ == '__main__':
    main()
