"""
OGB Graph Classification — ogbg-molhiv
=======================================
Self-contained training pipeline for the OGB ogbg-molhiv benchmark.

Key differences from the TUDataset pipeline:
  - Dataset    : ogb.graphproppred.PygGraphPropPredDataset
  - Split      : scaffold split from dataset.get_idx_split() (fixed, not CV)
  - Metric     : ROC-AUC via ogb.graphproppred.Evaluator  (not accuracy)
  - Loss       : BCEWithLogitsLoss  (binary, single output)
  - Output dim : 1  (RBMGraphNet with num_classes=1)

Usage
-----
    cd graph_classification
    python ogb_train.py                               # default config
    python ogb_train.py --hidden_dim 256 --num_layers 5 --use_jk
    python ogb_train.py --config configs/ogbg_molhiv.json

Requires: ogb>=1.3.6  (pip install ogb)
"""

import argparse
import json
import os
import sys
import time
import datetime

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch_geometric.loader import DataLoader

# ── PyTorch 2.6+ compatibility: ogb uses torch.load without weights_only ─────
# Register all PyG data classes that appear in OGB's serialised .pt files.
try:
    import torch_geometric.data.data as _pyg_data
    _safe = [
        getattr(_pyg_data, name)
        for name in dir(_pyg_data)
        if isinstance(getattr(_pyg_data, name, None), type)
    ]
    torch.serialization.add_safe_globals(_safe)
except Exception:
    pass  # older PyTorch / PyG — no-op

# ── make experiments/ importable (for RBMContrastiveDivergenceLayer) ─────────
_HERE        = os.path.dirname(os.path.abspath(__file__))
_EXPERIMENTS = os.path.join(_HERE, '..', 'experiments')
if _EXPERIMENTS not in sys.path:
    sys.path.insert(0, _EXPERIMENTS)

from model import get_graph_model  # RBMGraphNet

try:
    from ogb.graphproppred import PygGraphPropPredDataset, Evaluator
    from ogb.graphproppred.mol_encoder import AtomEncoder
except ImportError:
    raise ImportError(
        "ogb not found. Install with:  pip install ogb"
    )


# ─────────────────────────────────────────────────────────────────────────────
# Wrapper: AtomEncoder → RBMGraphNet
# ─────────────────────────────────────────────────────────────────────────────

class VirtualNodeTransform:
    """
    Adds a virtual node to every graph.

    The virtual node is connected bidirectionally to every real node.
    It participates naturally in BGN's symmetric message passing, giving
    every node access to global graph information after a single hop.

    Virtual node features are set to all-zeros (a valid OGB atom index
    for each of the 9 categorical attributes).

    This is the single most effective trick on ogbg-molhiv (+3-5% ROC-AUC).
    """

    def __call__(self, data):
        n   = data.num_nodes
        dev = data.edge_index.device if data.edge_index is not None else 'cpu'

        # Virtual node index = n  (appended as last node)
        vn = n

        # Edges: real→vn and vn→real for all real nodes
        real_nodes = torch.arange(n, dtype=torch.long, device=dev)
        vn_idx     = torch.full((n,), vn, dtype=torch.long, device=dev)

        new_edges = torch.stack([
            torch.cat([real_nodes, vn_idx]),   # source
            torch.cat([vn_idx,     real_nodes]) # target
        ], dim=0)

        if data.edge_index is not None and data.edge_index.numel() > 0:
            data.edge_index = torch.cat([data.edge_index, new_edges], dim=1)
        else:
            data.edge_index = new_edges

        # Virtual node feature: zeros with same dtype and shape as real nodes
        if data.x is not None:
            vn_feat = torch.zeros(1, data.x.size(1),
                                  dtype=data.x.dtype, device=dev)
            data.x  = torch.cat([data.x, vn_feat], dim=0)
        else:
            data.x = torch.zeros(n + 1, 1, dtype=torch.float)

        data.num_nodes = n + 1
        return data


class BGNMolHIV(torch.nn.Module):
    """
    Wraps RBMGraphNet with an OGB AtomEncoder.

    OGB atom features are 9-dim integer-encoded categoricals.  Treating them
    as raw floats destroys the embedding structure.  AtomEncoder creates a
    learnable embedding per attribute and sums them into a dense vector of
    size `emb_dim`, which is then fed to the RBM layers as node features.

    We set RBMGraphNet's in_features = emb_dim so the first RBM layer matches.
    """

    def __init__(self, bgn_model: torch.nn.Module, emb_dim: int):
        super().__init__()
        self.atom_encoder = AtomEncoder(emb_dim=emb_dim)
        self.bgn = bgn_model

    def forward(self, data):
        # data.x is Long [N, 9]; AtomEncoder returns Float [N, emb_dim]
        data.x = self.atom_encoder(data.x)
        return self.bgn(data)

    def reset_parameters(self):
        for emb in self.atom_encoder.atom_embedding_list:
            torch.nn.init.xavier_uniform_(emb.weight)
        self.bgn.reset_parameters()

# ─────────────────────────────────────────────────────────────────────────────
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
GREEN = "\033[92m"; RED = "\033[91m"; RESET = "\033[0m"
print(f"{'[OGB]'} Device: "
      f"{GREEN + torch.cuda.get_device_name(0) + RESET if device.type == 'cuda' else RED + 'CPU' + RESET}")


# ─────────────────────────────────────────────────────────────────────────────
# Training / Evaluation
# ─────────────────────────────────────────────────────────────────────────────

def train_epoch(model, loader, optimizer):
    """One epoch of mini-batch training with BCEWithLogitsLoss."""
    model.train()
    total_loss = 0.0
    n_graphs   = 0

    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()

        pred = model(batch)               # [B, 1]
        y    = batch.y.float().view(-1, 1)

        # Mask out NaN labels (ogbg-molpcba style, but molhiv has no NaN)
        valid = ~torch.isnan(y)
        loss  = F.binary_cross_entropy_with_logits(
            pred[valid], y[valid]
        )

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item() * batch.num_graphs
        n_graphs   += batch.num_graphs

    return total_loss / n_graphs


@torch.no_grad()
def evaluate(model, loader, evaluator):
    """
    Evaluate ROC-AUC using the OGB Evaluator.

    Returns:
        roc_auc : float
    """
    model.eval()
    y_true_list = []
    y_pred_list = []

    for batch in loader:
        batch  = batch.to(device)
        pred   = model(batch)             # [B, 1]  (raw logits)
        y_true = batch.y.view(-1, 1)

        y_true_list.append(y_true.cpu())
        y_pred_list.append(pred.cpu())

    y_true = torch.cat(y_true_list, dim=0).numpy()
    y_pred = torch.cat(y_pred_list, dim=0).numpy()

    result = evaluator.eval({
        'y_true': y_true,
        'y_pred': y_pred,
    })
    return result['rocauc']


# ─────────────────────────────────────────────────────────────────────────────
# Full training run (single scaffold split)
# ─────────────────────────────────────────────────────────────────────────────

def run_molhiv(
    hidden_dim       : int   = 256,
    num_layers       : int   = 5,
    readout          : str   = 'mean+max',
    dropout          : float = 0.5,
    k_steps          : int   = 1,
    alpha            : float = 0.1,
    residual         : float = 0.5,
    forward_sampling : str   = 'gumbel_softmax',
    backward_sampling: str   = 'sigmoid',
    use_jk           : bool  = True,
    # training
    epochs           : int   = 300,
    batch_size       : int   = 64,
    lr               : float = 1e-3,
    weight_decay     : float = 0.0,
    patience         : int   = 50,
    use_cosine_lr    : bool  = True,
    seed             : int   = 42,
    # output
    results_dir      : str   = 'results/ogb',
    verbose          : bool  = True,
    num_runs         : int   = 10,
):
    """
    Train RBMGraphNet on ogbg-molhiv for `num_runs` independent runs
    (each with a fresh parameter initialisation) and report mean ± std ROC-AUC.

    OGB uses a fixed scaffold split — we do not re-split per run, only
    re-initialise model weights.  This matches the standard OGB protocol
    (multiple runs for variance estimation).
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    # ── Load dataset ──────────────────────────────────────────────────────────
    root = os.path.join(_HERE, '..', 'data', 'ogb')
    print(f"\n[OGB] Loading ogbg-molhiv …")
    dataset   = PygGraphPropPredDataset(name='ogbg-molhiv', root=root,
                                        transform=VirtualNodeTransform())
    evaluator = Evaluator(name='ogbg-molhiv')
    split_idx = dataset.get_idx_split()

    print(f"[OGB] Graphs  : {len(dataset)}")
    print(f"[OGB] Features: {dataset.num_features}")
    print(f"[OGB] Train / Val / Test  : "
          f"{len(split_idx['train'])} / "
          f"{len(split_idx['valid'])} / "
          f"{len(split_idx['test'])}")

    train_dataset = dataset[split_idx['train']]
    val_dataset   = dataset[split_idx['valid']]
    test_dataset  = dataset[split_idx['test']]

    train_loader = DataLoader(train_dataset, batch_size=batch_size,
                              shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_dataset,   batch_size=batch_size,
                              shuffle=False, num_workers=0)
    test_loader  = DataLoader(test_dataset,  batch_size=batch_size,
                              shuffle=False, num_workers=0)

    # ── Build model (num_classes=1 for binary BCE) ────────────────────────────
    # AtomEncoder maps the 9 integer OGB atom features → dense float [N, hidden_dim].
    # The RBM layers therefore see in_features=hidden_dim, not dataset.num_features=9.
    class _OGBDatasetProxy:
        num_features = hidden_dim   # AtomEncoder output dim = hidden_dim
        num_classes  = 1            # binary: single logit + BCEWithLogitsLoss

    val_rocaucs  = []
    test_rocaucs = []

    os.makedirs(results_dir, exist_ok=True)

    for run_idx in range(num_runs):
        print(f"\n{'─' * 60}")
        print(f"  Run {run_idx + 1} / {num_runs}")
        print(f"{'─' * 60}")

        # Fresh model each run
        torch.manual_seed(seed + run_idx)
        bgn = get_graph_model(
            'RBMGraphNet',
            _OGBDatasetProxy(),
            hidden_dim       = hidden_dim,
            num_layers       = num_layers,
            readout          = readout,
            dropout          = dropout,
            k_steps          = k_steps,
            alpha            = alpha,
            residual         = residual,
            forward_sampling = forward_sampling,
            backward_sampling= backward_sampling,
            use_jk           = use_jk,
        )
        model = BGNMolHIV(bgn, emb_dim=hidden_dim).to(device)
        model.reset_parameters()

        optimizer = torch.optim.Adam(
            model.parameters(), lr=lr, weight_decay=weight_decay
        )
        scheduler = (
            CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
            if use_cosine_lr else None
        )

        best_val_roc  = 0.0
        best_test_roc = 0.0
        no_improve    = 0
        ema_val       = 0.0   # exponential moving average for stable early stopping
        ema_alpha     = 0.2   # weight on new observation (lower = smoother)

        for epoch in range(1, epochs + 1):
            t0        = time.perf_counter()
            train_loss = train_epoch(model, train_loader, optimizer)
            val_roc    = evaluate(model, val_loader, evaluator)

            if scheduler is not None:
                scheduler.step()

            # EMA-smoothed val score drives early stopping so one noisy epoch
            # doesn't prematurely terminate training
            ema_val = ema_alpha * val_roc + (1 - ema_alpha) * ema_val

            # Track the true (unsmoothed) best for model selection
            if val_roc > best_val_roc:
                best_val_roc  = val_roc
                best_test_roc = evaluate(model, test_loader, evaluator)
                no_improve    = 0
            elif ema_val < best_val_roc - 0.005:
                # Only count against patience when the smoothed trend is declining
                no_improve += 1
            # else: flat / noisy but not declining — don't penalise

            elapsed = time.perf_counter() - t0
            if verbose and (epoch % 10 == 0 or epoch == 1):
                print(
                    f"  Ep {epoch:>3d}/{epochs} | "
                    f"Loss {train_loss:.4f} | "
                    f"Val ROC-AUC {val_roc:.4f} | "
                    f"Best Val {best_val_roc:.4f} | "
                    f"Test@Best {best_test_roc:.4f} | "
                    f"{elapsed:.1f}s"
                )

            if patience > 0 and no_improve >= patience:
                if verbose:
                    print(f"  Early stopping at epoch {epoch}.")
                break

        val_rocaucs.append(best_val_roc)
        test_rocaucs.append(best_test_roc)
        print(f"\n  Run {run_idx + 1} done — "
              f"Val: {best_val_roc:.4f}  Test: {best_test_roc:.4f}")

    # ── Aggregate ─────────────────────────────────────────────────────────────
    mean_val  = float(np.mean(val_rocaucs))
    std_val   = float(np.std(val_rocaucs))
    mean_test = float(np.mean(test_rocaucs))
    std_test  = float(np.std(test_rocaucs))

    print(f"\n{'=' * 60}")
    print(f"  ogbg-molhiv  ({num_runs} runs)")
    print(f"{'=' * 60}")
    print(f"  Val  ROC-AUC : {mean_val:.4f} ± {std_val:.4f}")
    print(f"  Test ROC-AUC : {mean_test:.4f} ± {std_test:.4f}")
    print(f"{'=' * 60}\n")

    # ── Save results ──────────────────────────────────────────────────────────
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    result_path = os.path.join(
        results_dir,
        f"ogbg_molhiv_h{hidden_dim}_L{num_layers}_k{k_steps}_{ts}.json"
    )
    results = {
        'dataset'       : 'ogbg-molhiv',
        'metric'        : 'rocauc',
        'num_runs'      : num_runs,
        'val_rocaucs'   : val_rocaucs,
        'test_rocaucs'  : test_rocaucs,
        'mean_val'      : mean_val,
        'std_val'       : std_val,
        'mean_test'     : mean_test,
        'std_test'      : std_test,
        'config'        : {
            'hidden_dim': hidden_dim, 'num_layers': num_layers,
            'k_steps': k_steps, 'alpha': alpha, 'residual': residual,
            'dropout': dropout, 'readout': readout, 'use_jk': use_jk,
            'epochs': epochs, 'batch_size': batch_size,
            'lr': lr, 'weight_decay': weight_decay,
            'patience': patience, 'seed': seed,
        },
    }
    with open(result_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"  Results saved → {result_path}")

    return results


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def build_parser():
    p = argparse.ArgumentParser(
        description='RBMGraphNet on ogbg-molhiv (ROC-AUC)'
    )
    p.add_argument('--config',           type=str,   default=None)
    p.add_argument('--hidden_dim',       type=int,   default=256)
    p.add_argument('--num_layers',       type=int,   default=5)
    p.add_argument('--readout',          type=str,   default='mean+max')
    p.add_argument('--dropout',          type=float, default=0.5)
    p.add_argument('--k_steps',          type=int,   default=1)
    p.add_argument('--alpha',            type=float, default=0.1)
    p.add_argument('--residual',         type=float, default=0.5)
    p.add_argument('--forward_sampling', type=str,   default='gumbel_softmax')
    p.add_argument('--backward_sampling',type=str,   default='sigmoid')
    p.add_argument('--use_jk',           action='store_true', default=True)
    p.add_argument('--epochs',           type=int,   default=300)
    p.add_argument('--batch_size',       type=int,   default=64)
    p.add_argument('--lr',               type=float, default=1e-3)
    p.add_argument('--weight_decay',     type=float, default=0.0)
    p.add_argument('--patience',         type=int,   default=50)
    p.add_argument('--no_cosine_lr',     action='store_true')
    p.add_argument('--seed',             type=int,   default=42)
    p.add_argument('--num_runs',         type=int,   default=10)
    p.add_argument('--results_dir',      type=str,   default='results/ogb')
    p.add_argument('--verbose',          action='store_true', default=True)
    return p


if __name__ == '__main__':
    args = build_parser().parse_args()

    # Load JSON config if given (overrides defaults)
    cfg = vars(args)
    if args.config:
        with open(args.config) as f:
            cfg.update(json.load(f))

    run_molhiv(
        hidden_dim        = cfg['hidden_dim'],
        num_layers        = cfg['num_layers'],
        readout           = cfg['readout'],
        dropout           = cfg['dropout'],
        k_steps           = cfg['k_steps'],
        alpha             = cfg['alpha'],
        residual          = cfg['residual'],
        forward_sampling  = cfg['forward_sampling'],
        backward_sampling = cfg['backward_sampling'],
        use_jk            = cfg['use_jk'],
        epochs            = cfg['epochs'],
        batch_size        = cfg['batch_size'],
        lr                = cfg['lr'],
        weight_decay      = cfg['weight_decay'],
        patience          = cfg['patience'],
        use_cosine_lr     = not cfg.get('no_cosine_lr', False),
        seed              = cfg['seed'],
        num_runs          = cfg['num_runs'],
        results_dir       = cfg['results_dir'],
        verbose           = cfg['verbose'],
    )
