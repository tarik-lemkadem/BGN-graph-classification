# BGN Graph Classification

Graph-level extension of the **RBM-based Graph Neural Network** from the BGN project.
Adapts the existing `RBMContrastiveDivergenceLayer` (in `experiments/`) to graph classification by stacking RBM message-passing layers and adding a differentiable graph-level readout.

---

## Architecture

```
Input node features  x ∈ ℝ^{N×d_in}
        ↓
[RBMContrastiveDivergenceLayer] × L      (RBM message passing + CD-k training)
        ↓  ℝ^{N×d_hidden}
Graph Readout  mean‖max  →  ℝ^{2·d_hidden}
        ↓
MLP classifier  (Linear → BN → ReLU → Dropout → Linear)
        ↓  ℝ^{num_classes}
```

---

## File structure

```
graph_classification/
├── __init__.py
├── graph_datasets.py   ← TUDataset loader + k-fold CV splits
├── model.py            ← RBMGraphNet + get_graph_model factory
├── train.py            ← train_epoch / evaluate / run_fold / run_cv
├── main.py             ← CLI entry point with JSON config support
└── configs/
    ├── mutag.json
    ├── proteins.json
    ├── benchmark_sweep.json     ← 6 datasets in one run
    └── hyperparam_sweep.json    ← grid search on hidden_dim × num_layers
```

---

## Quick start

```bash
cd Code/BGN/graph_classification

# Single dataset
python main.py --dataset MUTAG

# From a config file
python main.py --config configs/mutag.json

# Full benchmark (6 datasets)
python main.py --config configs/benchmark_sweep.json

# Override params at CLI
python main.py --dataset PROTEINS --hidden_dim 128 --num_layers 4 --epochs 300
```

---

## Supported datasets

| Name          | Alias     | Type          | Graphs | Classes |
|---------------|-----------|---------------|--------|---------|
| MUTAG         | mutag     | Chemical      | 188    | 2       |
| PROTEINS      | proteins  | Bioinformatics| 1113   | 2       |
| DD            | dd        | Bioinformatics| 1178   | 2       |
| NCI1          | nci1      | Chemical      | 4110   | 2       |
| NCI109        | nci109    | Chemical      | 4127   | 2       |
| IMDB-BINARY   | imdb-b    | Social        | 1000   | 2       |
| IMDB-MULTI    | imdb-m    | Social        | 1500   | 3       |
| COLLAB        | collab    | Social        | 5000   | 3       |
| REDDIT-BINARY | rdt-b     | Social        | 2000   | 2       |
| ENZYMES       | enzymes   | Bioinformatics| 600    | 6       |

---

## Key hyper-parameters

| Parameter          | Default       | Description                              |
|--------------------|---------------|------------------------------------------|
| `hidden_dim`       | 64            | RBM layer width                          |
| `num_layers`       | 3             | Number of RBM layers                     |
| `readout`          | `mean+max`    | Graph pooling: mean/sum/max/mean+max     |
| `k_steps`          | 1             | CD-k Gibbs steps                         |
| `alpha`            | 0.1           | Self-loop weight in neighbour aggregation|
| `residual`         | 0.5           | Residual blending coefficient            |
| `forward_sampling` | gumbel_softmax| RBM hidden sampling method               |
| `use_jk`           | false         | Jumping Knowledge (concat all layers)    |
| `dropout`          | 0.5           | Dropout probability                      |
| `lr`               | 0.001         | Adam learning rate                       |
| `epochs`           | 200           | Max training epochs per fold             |
| `patience`         | 50            | Early stopping patience                  |

---

## Dependencies

Same as the parent BGN project (`requirements.txt`). Ensure:
- `torch >= 2.0`
- `torch_geometric >= 2.3`
- `tensorboard`
