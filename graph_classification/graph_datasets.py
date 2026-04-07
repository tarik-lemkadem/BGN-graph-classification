"""
Graph Classification Dataset Loader
=====================================
Supports TU benchmark datasets (MUTAG, PROTEINS, DD, NCI1, NCI109,
IMDB-B, IMDB-M, COLLAB, RDT-B) via torch_geometric.datasets.TUDataset.

Usage:
    from graph_datasets import get_graph_dataset, get_dataloaders
    dataset = get_graph_dataset('MUTAG')
    train_loader, val_loader, test_loader = get_dataloaders(dataset, folds=10)
"""

import os
import os.path as osp
import torch
import numpy as np
from torch_geometric.datasets import TUDataset
from torch_geometric.loader import DataLoader
import torch_geometric.transforms as T


# ── Datasets that have no node features → we use node degree as feature ─────
DEGREE_FEATURE_DATASETS = {
    'IMDB-BINARY', 'IMDB-MULTI', 'COLLAB',
    'REDDIT-BINARY', 'REDDIT-MULTI-5K', 'REDDIT-MULTI-12K',
}

# ── Name aliases for convenience ─────────────────────────────────────────────
DATASET_ALIASES = {
    'mutag':   'MUTAG',
    'proteins':'PROTEINS',
    'dd':      'DD',
    'nci1':    'NCI1',
    'nci109':  'NCI109',
    'imdb-b':  'IMDB-BINARY',
    'imdbb':   'IMDB-BINARY',
    'imdb-m':  'IMDB-MULTI',
    'imdbm':   'IMDB-MULTI',
    'collab':  'COLLAB',
    'rdt-b':   'REDDIT-BINARY',
    'rdtb':    'REDDIT-BINARY',
    'rdt-m5':  'REDDIT-MULTI-5K',
    'enzymes': 'ENZYMES',
    'ptc_mr':  'PTC_MR',
}


class NodeDegreeTransform:
    """Assign one-hot node degree as node feature for degree-only datasets."""
    def __init__(self, max_degree=None):
        self.max_degree = max_degree

    def __call__(self, data):
        if data.x is None:
            row = data.edge_index[0]
            deg = torch.zeros(data.num_nodes, dtype=torch.long)
            deg.scatter_add_(0, row, torch.ones_like(row))
            if self.max_degree is not None:
                deg = deg.clamp(max=self.max_degree)
                data.x = torch.nn.functional.one_hot(
                    deg, num_classes=self.max_degree + 1
                ).float()
            else:
                data.x = deg.float().unsqueeze(-1)
        return data


def get_graph_dataset(name: str, root_dir: str = None, normalize: bool = True):
    """
    Load a graph classification benchmark dataset.

    Args:
        name:        Dataset name (case-insensitive). Supports aliases like 'imdb-b'.
        root_dir:    Path to store downloaded data. Defaults to ../data/<name>.
        normalize:   Whether to normalize node features (L1 row-normalise).

    Returns:
        dataset: TUDataset with attributes:
            - dataset.num_features  (int)
            - dataset.num_classes   (int)
            - len(dataset)          (number of graphs)
    """
    # Resolve alias
    canonical = DATASET_ALIASES.get(name.lower(), name.upper())

    # Default data root
    if root_dir is None:
        root_dir = osp.join(
            osp.dirname(osp.abspath(__file__)), '..', 'data', canonical
        )
    os.makedirs(root_dir, exist_ok=True)

    # Build transform list
    transforms = []

    if canonical in DEGREE_FEATURE_DATASETS:
        # Pre-compute max degree for a consistent one-hot size
        # We first load bare dataset to find max degree
        raw = TUDataset(root=root_dir, name=canonical, use_node_attr=False)
        max_deg = 0
        for g in raw:
            row = g.edge_index[0]
            deg = torch.zeros(g.num_nodes, dtype=torch.long)
            deg.scatter_add_(0, row, torch.ones_like(row))
            max_deg = max(max_deg, int(deg.max()))
        transforms.append(NodeDegreeTransform(max_degree=max_deg))

    if normalize:
        transforms.append(T.NormalizeFeatures())

    transform = T.Compose(transforms) if transforms else None

    dataset = TUDataset(
        root=root_dir,
        name=canonical,
        transform=transform,
        use_node_attr=True,   # include chemical features when available
        use_edge_attr=False,  # skip edge attributes for simplicity
        cleaned=False,
    )

    print(f"\n{'=' * 55}")
    print(f"Dataset : {canonical}")
    print(f"Graphs  : {len(dataset)}")
    print(f"Classes : {dataset.num_classes}")
    print(f"Features: {dataset.num_features}")
    avg_nodes = np.mean([g.num_nodes for g in dataset])
    avg_edges = np.mean([g.num_edges for g in dataset])
    print(f"Avg nodes/graph : {avg_nodes:.1f}")
    print(f"Avg edges/graph : {avg_edges:.1f}")
    print(f"{'=' * 55}\n")

    return dataset


# ── Cross-validation splits ───────────────────────────────────────────────────

def k_fold_indices(dataset_size: int, folds: int = 10, seed: int = 42):
    """
    Yield (train_idx, val_idx, test_idx) for each of `folds` folds.

    For a standard 10-fold CV:
      - test  = fold i
      - val   = fold (i-1) % folds
      - train = remaining folds
    """
    rng = np.random.RandomState(seed)
    indices = rng.permutation(dataset_size)
    fold_size = dataset_size // folds
    folds_list = [
        indices[i * fold_size: (i + 1) * fold_size]
        for i in range(folds)
    ]
    # Last fold absorbs the remainder
    folds_list[-1] = np.concatenate([folds_list[-1],
                                     indices[folds * fold_size:]])

    for i in range(folds):
        test_idx     = folds_list[i]
        val_fold_idx = (i - 1) % folds

        # When folds <= 2, val and test may be the only two folds, leaving
        # nothing for training.  In that case we use every non-test fold for
        # both training AND validation (standard practice for very small folds).
        if val_fold_idx == i:
            # folds == 1 edge-case: val = test
            val_idx   = test_idx
            train_idx = test_idx
        else:
            val_idx = folds_list[val_fold_idx]
            train_folds = [
                folds_list[j] for j in range(folds)
                if j != i and j != val_fold_idx
            ]
            if len(train_folds) == 0:
                # folds == 2: no fold left after removing test + val →
                # train on the val fold (only 2 folds total, so val doubles as train)
                train_idx = val_idx
            else:
                train_idx = np.concatenate(train_folds)

        yield train_idx, val_idx, test_idx


def get_dataloaders(
    dataset,
    fold_idx: int = 0,
    folds: int = 10,
    batch_size: int = 32,
    seed: int = 42,
    num_workers: int = 0,
):
    """
    Return (train_loader, val_loader, test_loader) for a given CV fold.

    Args:
        dataset:     TUDataset (or any list-indexable graph dataset).
        fold_idx:    Which fold to use as test (0 … folds-1).
        folds:       Total number of CV folds.
        batch_size:  Mini-batch size.
        seed:        Random seed for reproducible splits.
        num_workers: DataLoader workers.

    Returns:
        train_loader, val_loader, test_loader
    """
    splits = list(k_fold_indices(len(dataset), folds=folds, seed=seed))
    train_idx, val_idx, test_idx = splits[fold_idx]

    train_dataset = dataset[torch.tensor(train_idx, dtype=torch.long)]
    val_dataset   = dataset[torch.tensor(val_idx,   dtype=torch.long)]
    test_dataset  = dataset[torch.tensor(test_idx,  dtype=torch.long)]

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, drop_last=False
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers
    )

    print(f"Fold {fold_idx + 1}/{folds}  |  "
          f"Train: {len(train_dataset)}  "
          f"Val: {len(val_dataset)}  "
          f"Test: {len(test_dataset)}")

    return train_loader, val_loader, test_loader


if __name__ == '__main__':
    # Quick smoke test
    for ds_name in ['MUTAG', 'PROTEINS', 'imdb-b']:
        dataset = get_graph_dataset(ds_name)
        train_l, val_l, test_l = get_dataloaders(dataset, fold_idx=0)
        batch = next(iter(train_l))
        print(f"{ds_name}: batch x={batch.x.shape}, y={batch.y.shape}, "
              f"batch_vec={batch.batch.max().item() + 1} graphs")
