# BGN Experiments — Reproducibility Guide

## Requirements

```bash
pip install -r requirements.txt
```

Key dependencies:
- Python ≥ 3.10
- PyTorch 2.7.0 + CUDA 12.8
- PyTorch Geometric 2.6.1
- scikit-learn, numpy, pandas, tensorboard

---

## Repository Layout

```
BGN/
├── experiments/            # Node classification (RBMConvNet + baselines)
│   ├── rbm.py              # RBMContrastiveDivergenceLayer (core layer)
│   ├── sampling.py         # Differentiable sampling strategies
│   ├── gbn_train.py        # Training/evaluation loop
│   └── configs/            # JSON configs for node classification
│
├── graph_classification/   # Graph classification (RBMGraphNet)
│   ├── model.py            # RBMGraphNet
│   ├── train.py            # train_epoch, run_fold, run_cv
│   ├── graph_datasets.py   # TUDataset loader + k-fold splits
│   ├── main.py             # CLI entry point
│   ├── configs/            # JSON experiment configs
│   └── results/            # Saved JSON + CSV results
│
└── paper/                  # LaTeX paper
    ├── main.tex
    ├── tables.tex
    ├── appendix.tex
    └── bgn.bib
```

---

## Reproducing Graph Classification Results

### 1. Default benchmark (Table 1 in the paper)

Run the full 5-dataset benchmark with default BGN settings:

```bash
cd graph_classification
python main.py --config configs/benchmark_sweep.json
```

This runs 10-fold CV (seed=42) on:
**MUTAG, PROTEINS, NCI1, IMDB-BINARY, IMDB-MULTI**

Expected results (test accuracy, mean ± std):

| Dataset     | Expected            |
|-------------|---------------------|
| MUTAG       | 79.9 ± 7.4 %        |
| PROTEINS    | 71.7 ± 3.4 %        |
| NCI1        | 62.4 ± 2.0 %        |
| IMDB-BINARY | 73.8 ± 2.9 %        |
| IMDB-MULTI  | 52.0 ± 4.6 %        |

### 2. Single dataset

```bash
cd graph_classification

# MUTAG with default settings
python main.py --dataset MUTAG

# PROTEINS with custom config
python main.py --dataset PROTEINS --hidden_dim 128 --num_layers 4

# From a pre-existing config file
python main.py --config configs/mutag.json
```

### 3. Hyperparameter sweep (MUTAG ablation)

```bash
cd graph_classification

# Run the full ablation sweep on MUTAG
python main.py --config configs/sweep_mutag.json
```

Results are saved to `results/sweep_mutag/` as individual JSON files
and appended to `results/results.csv`.

### 4. Full hyperparameter grid (144 configurations)

```bash
cd graph_classification
python main.py --config configs/hyperparam_sweep_full.json
```

**Warning**: This runs 144 × 10 folds, which is very compute-intensive.

---

## Configuration Format

All experiment configs are JSON files with the following fields:

```json
{
  "dataset": "MUTAG",           // or list for sweep
  "model": "RBMGraphNet",
  "hidden_dim": 64,
  "num_layers": 3,
  "k_steps": 1,                 // CD-k Gibbs steps
  "alpha": 0.1,                 // self-loop weight
  "residual": 0.5,              // feature blend coefficient β
  "dropout": 0.5,
  "readout": "mean+max",        // mean | sum | max | mean+max
  "use_jk": false,              // Jumping Knowledge
  "forward_sampling": "gumbel_softmax",
  "backward_sampling": "sigmoid",
  "folds": 10,
  "epochs": 200,
  "batch_size": 32,
  "lr": 0.001,
  "weight_decay": 0.0001,
  "patience": 50,
  "lr_schedule": true,
  "seed": 42
}
```

List-valued fields are expanded into a Cartesian product:
```json
{
  "dataset": ["MUTAG", "PROTEINS"],
  "num_layers": [2, 3, 4]
}
```
This generates 6 separate experiments.

---

## Results Format

Each experiment saves:
1. **Per-experiment JSON** in `results/<tag>.json`:
   ```json
   {
     "val_accs":  [...],   // per-fold validation accuracy
     "test_accs": [...],   // per-fold test accuracy
     "mean_val":  0.XXX,
     "std_val":   0.XXX,
     "mean_test": 0.XXX,
     "std_test":  0.XXX
   }
   ```

2. **Master CSV** `results/results.csv` — one row per experiment,
   including all hyperparameters and all per-fold results.

3. **TensorBoard logs** in `runs_graph/` (if `log_dir` is set in config).

---

## Node Classification Experiments

```bash
cd experiments

# Citation networks (Cora, CiteSeer, PubMed)
python gbn.py --config configs/config_citation.json

# Heterophilous benchmarks (Cornell, Texas, Wisconsin, Actor)
python gbn.py --config configs/config_hetero.json

# OGB benchmarks (ogbn-arxiv)
python gbn.py --config configs/config_ogb.json

# Single dataset
python gbn.py --dataset cora
```

---

## Compiling the Paper

```bash
cd paper

# Requires a LaTeX distribution with ICML 2025 style files
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

The ICML 2025 style file (`icml2025.sty`) must be placed in `paper/`.
Download from: https://icml.cc/Conferences/2025/CallForPapers

---

## Key Implementation Files

| File | Purpose |
|------|---------|
| `experiments/rbm.py:24` | `RBMContrastiveDivergenceLayer` — core RBM layer |
| `experiments/sampling.py` | `ConditionalSampler` — Gumbel-Softmax, Bernoulli, etc. |
| `graph_classification/model.py:73` | `RBMGraphNet` — full graph classification model |
| `graph_classification/train.py:40` | `train_epoch` — single epoch mini-batch training |
| `graph_classification/train.py:107` | `run_fold` — CV fold with early stopping |
| `graph_classification/train.py:216` | `run_cv` — 10-fold cross-validation runner |
| `graph_classification/graph_datasets.py` | Dataset loading + stratified k-fold splits |
| `graph_classification/main.py` | CLI entry point + config expansion |

---

## Seed and Reproducibility

- All experiments use seed 42 by default.
- Data splits are computed deterministically via `StratifiedKFold(n_splits=10, shuffle=True, random_state=seed)`.
- Model parameters are re-initialised at the start of each fold via `model.reset_parameters()`.
- Gumbel-Softmax sampling introduces inherent stochasticity during training; inference is deterministic (uses sigmoid instead of Gumbel-Softmax).

To change the seed:
```bash
python main.py --dataset MUTAG --seed 123
```

---

## Hardware

All results in the paper were produced on a single NVIDIA GPU with CUDA 12.8.
CPU-only runs are supported but significantly slower.

Approximate wall-clock time (GPU, default config):
- MUTAG (10-fold): ~2–3 minutes
- PROTEINS (10-fold): ~8–12 minutes
- NCI1 (10-fold): ~20–30 minutes
- IMDB-BINARY (10-fold): ~10–15 minutes
- IMDB-MULTI (10-fold): ~12–18 minutes
