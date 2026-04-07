"""
PCQM4Mv2 — OGB Large-Scale Challenge
======================================
Training pipeline for PCQM4Mv2, the largest standard GNN regression benchmark.

Key facts
---------
  Dataset  : ~3.74M molecular graphs (quantum chemistry)
  Task     : Regression — predict HOMO-LUMO gap (eV)
  Metric   : MAE (mean absolute error) — lower is better
  Split    : Random (train / valid / test-dev / test-challenge)
  Test labels : HIDDEN — evaluate on valid set; submit test-dev to leaderboard
  API      : ogb.lsc.PygPCQM4Mv2Dataset + PCQM4Mv2Evaluator

Differences from ogb_train.py (ogbg-molhiv)
--------------------------------------------
  Loss     : L1Loss (MAE) instead of BCEWithLogitsLoss
  Output   : single float (regression), no sigmoid
  Metric   : MAE ↓  (not ROC-AUC ↑)
  Evaluator: ogb.lsc.PCQM4Mv2Evaluator
  Scale    : 3.7M train graphs → larger batch, fewer epochs

Usage
-----
    cd graph_classification
    python pcqm4m_train.py                            # defaults
    python pcqm4m_train.py --config configs/pcqm4mv2.json
    python pcqm4m_train.py --hidden_dim 128 --num_layers 3 --epochs 50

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
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

# ── PyTorch 2.6+ compatibility: ogb/pyg serialised files ─────────────────────
try:
    import torch_geometric.data.data as _pyg_data
    _safe = [
        getattr(_pyg_data, name)
        for name in dir(_pyg_data)
        if isinstance(getattr(_pyg_data, name, None), type)
    ]
    torch.serialization.add_safe_globals(_safe)
except Exception:
    pass

# ── Make experiments/ importable ─────────────────────────────────────────────
_HERE        = os.path.dirname(os.path.abspath(__file__))
_EXPERIMENTS = os.path.join(_HERE, '..', 'experiments')
if _EXPERIMENTS not in sys.path:
    sys.path.insert(0, _EXPERIMENTS)

from model import get_graph_model   # RBMGraphNet

try:
    from ogb.lsc import PygPCQM4Mv2Dataset, PCQM4Mv2Evaluator
    from ogb.graphproppred.mol_encoder import AtomEncoder
    from ogb.utils.mol import smiles2graph as _base_smiles2graph
except ImportError:
    raise ImportError(
        "ogb not found.  Install with:  pip install ogb\n"
        "RDKit also required:  pip install rdkit"
    )

# ── Safe SMILES parser ────────────────────────────────────────────────────────
# A handful of PCQM4Mv2 SMILES have unusual valences (e.g. Si with 5 bonds)
# that RDKit rejects by returning None.  We replace those with a single carbon
# placeholder so processing completes without crashing.
def _safe_smiles2graph(smiles: str) -> dict:
    try:
        return _base_smiles2graph(smiles)
    except (AttributeError, TypeError, Exception):
        # Fallback: single C atom, no bonds, all-zero features
        return {
            'edge_index': np.array([[], []], dtype=np.int64),
            'edge_feat':  np.zeros((0, 3),  dtype=np.int64),
            'node_feat':  np.zeros((1, 9),  dtype=np.int64),
            'num_nodes':  1,
        }


# ── On-disk chunk dataset — never loads more than 1 chunk into RAM ────────────
#
# Design
# ------
# Instead of InMemoryDataset (requires all ~17 GB in RAM), we keep the 13
# chunk files produced during processing and serve graphs directly from them.
#
# Training efficiency trick: ChunkSortedSampler groups graph indices by chunk
# so each chunk is loaded exactly once per epoch (no repeated I/O).
# With batch_size=256 and 300K graphs/chunk, one chunk covers ~1170 batches
# before we move to the next — effectively sequential I/O with full coverage.
#
# RAM budget: 1 chunk × ~1.4 GB + model + active batch ≈ 3–4 GB.

class _ChunkIndex:
    """Lightweight per-chunk metadata — only slices loaded, not feature tensors."""
    __slots__ = ('path', 'global_start', 'global_end', 'slices')

    def __init__(self, path, global_start, global_end, slices):
        self.path         = path
        self.global_start = global_start
        self.global_end   = global_end
        self.slices       = slices   # dict key → LongTensor [n_graphs+1]


class PCQM4Mv2ChunkDataset(torch.utils.data.Dataset):
    """
    Serves PCQM4Mv2 graphs from on-disk chunk files.

    - Processes SMILES → chunk .pt files on first run (same as before).
    - __getitem__ loads the relevant chunk on demand (LRU cache, 1 chunk).
    - Use with ChunkSortedSampler for sequential I/O and minimal RAM.
    """

    CHUNK_SIZE = 300_000

    def __init__(self, root: str, smiles2graph=None, transform=None):
        self.root          = root
        self.smiles2graph  = smiles2graph or _safe_smiles2graph
        self.transform     = transform
        self.raw_dir       = os.path.join(root, 'pcqm4m-v2', 'raw')
        self.proc_dir      = os.path.join(root, 'pcqm4m-v2', 'processed')
        self.chunk_dir     = os.path.join(self.proc_dir, '_chunks')

        os.makedirs(self.chunk_dir, exist_ok=True)

        self._ensure_raw()
        self._ensure_chunks()
        self._build_index()

        # LRU chunk cache: keep only the most-recently-used chunk in RAM
        self._cached_chunk_path = None
        self._cached_cd         = None
        self._cached_cs         = None

    # ── Raw data ──────────────────────────────────────────────────────────────

    def _ensure_raw(self):
        csv_path = os.path.join(self.raw_dir, 'data.csv.gz')
        if os.path.exists(csv_path):
            return
        url = ('https://dgl-data.s3-accelerate.amazonaws.com/'
               'dataset/OGB-LSC/pcqm4m-v2.zip')
        import urllib.request, zipfile
        zip_path = os.path.join(self.root, 'pcqm4m-v2.zip')
        print(f'[PCQM4Mv2] Downloading dataset …')
        os.makedirs(self.raw_dir, exist_ok=True)
        urllib.request.urlretrieve(url, zip_path)
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(self.root)
        os.remove(zip_path)

    # ── Chunk processing ──────────────────────────────────────────────────────

    def _ensure_chunks(self):
        import pandas as pd
        from tqdm import tqdm
        from torch_geometric.data import Data

        csv_path = os.path.join(self.raw_dir, 'data.csv.gz')
        df        = pd.read_csv(csv_path)
        n_total   = len(df)
        n_chunks  = (n_total + self.CHUNK_SIZE - 1) // self.CHUNK_SIZE

        for ci in range(n_chunks):
            cp = os.path.join(self.chunk_dir, f'chunk_{ci:04d}.pt')
            if os.path.exists(cp):
                continue

            start = ci * self.CHUNK_SIZE
            end   = min(start + self.CHUNK_SIZE, n_total)
            print(f'[PCQM4Mv2] Processing chunk {ci+1}/{n_chunks} ({start}–{end-1}) …',
                  flush=True)

            data_list = []
            for i in tqdm(range(start, end), desc=f'chunk {ci+1}', leave=False):
                graph = self.smiles2graph(df['smiles'].iloc[i])
                d = Data()
                d.__num_nodes__ = int(graph['num_nodes'])
                d.edge_index    = torch.from_numpy(graph['edge_index']).long()
                d.edge_attr     = torch.from_numpy(graph['edge_feat']).long()
                d.x             = torch.from_numpy(graph['node_feat']).long()
                d.y             = torch.tensor(
                    [df['homolumogap'].iloc[i]], dtype=torch.float32)
                data_list.append(d)

            # Use PyG collate to build the compact tensor representation
            from torch_geometric.data import InMemoryDataset as _IMD
            cd, cs = _IMD.collate(data_list)   # static method
            torch.save((cd, cs), cp)
            # Save slices separately — tiny (~10 MB) vs full chunk (~1.4 GB)
            # _build_index loads ONLY the slices file, never the full chunk
            torch.save(cs, cp.replace('.pt', '_slices.pt'))
            del data_list, cd, cs

    # ── Index: load only slice dicts (small) from each chunk ─────────────────

    def _build_index(self):
        # Only load the tiny *_slices.pt files (10 MB each), NOT the full chunks.
        # If a slices file is missing (old chunks pre-dating this code), extract it.
        chunk_files = sorted(
            f for f in os.listdir(self.chunk_dir)
            if f.endswith('.pt') and '_slices' not in f
        )
        self._chunks: list[_ChunkIndex] = []
        global_start = 0
        for cf in chunk_files:
            cp         = os.path.join(self.chunk_dir, cf)
            slices_path = cp.replace('.pt', '_slices.pt')
            if not os.path.exists(slices_path):
                # One-time extraction from the full chunk file
                print(f'[PCQM4Mv2] Extracting slices from {cf} …', flush=True)
                _, cs = torch.load(cp, weights_only=False)
                torch.save(cs, slices_path)
            else:
                cs = torch.load(slices_path, weights_only=False)
            n = cs['y'].shape[0] - 1          # graphs in this chunk
            self._chunks.append(_ChunkIndex(cp, global_start, global_start + n, cs))
            global_start += n
        self._total = global_start

        # Also save the OGB split indices once
        self._split_idx_path = os.path.join(self.proc_dir, 'split_idx.pt')
        if not os.path.exists(self._split_idx_path):
            self._save_split_idx()

    def _save_split_idx(self):
        """Derive and cache OGB split indices from the CSV 'split' column."""
        import pandas as pd
        csv_path = os.path.join(self.raw_dir, 'data.csv.gz')
        print('[PCQM4Mv2] Reading split column from CSV …', flush=True)
        df = pd.read_csv(csv_path)

        if 'split' not in df.columns:
            # Older OGB versions ship a separate split file (may be in raw/ or pcqm4m-v2/)
            split_file = os.path.join(self.raw_dir, 'split_dict.pt')
            if not os.path.exists(split_file):
                split_file = os.path.join(self.root, 'pcqm4m-v2', 'split_dict.pt')
            if os.path.exists(split_file):
                si = torch.load(split_file, weights_only=False)
                torch.save({'train': si['train'], 'valid': si['valid'],
                            'test-dev': si['test-dev']}, self._split_idx_path)
                return
            raise FileNotFoundError(
                "Cannot find split info in data.csv.gz or split_dict.pt. "
                "Please ensure ogb>=1.3.6 is installed and the data is complete.")

        train_idx = torch.tensor(
            df.index[df['split'] == 'train'].tolist(), dtype=torch.long)
        valid_idx = torch.tensor(
            df.index[df['split'] == 'valid'].tolist(), dtype=torch.long)
        test_idx  = torch.tensor(
            df.index[df['split'] == 'test-dev'].tolist(), dtype=torch.long)
        torch.save({'train': train_idx, 'valid': valid_idx,
                    'test-dev': test_idx}, self._split_idx_path)
        print(f'[PCQM4Mv2] Split saved: train={len(train_idx):,}  '
              f'valid={len(valid_idx):,}  test-dev={len(test_idx):,}', flush=True)

    def get_idx_split(self) -> dict:
        return torch.load(self._split_idx_path, weights_only=False)

    # ── Dataset interface ─────────────────────────────────────────────────────

    def __len__(self) -> int:
        return self._total

    def _load_chunk(self, chunk: _ChunkIndex):
        if self._cached_chunk_path != chunk.path:
            cd, _ = torch.load(chunk.path, weights_only=False)
            self._cached_cd         = cd
            self._cached_chunk_path = chunk.path

    def __getitem__(self, global_idx: int):
        # Binary search for the right chunk
        lo, hi = 0, len(self._chunks) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if self._chunks[mid].global_end <= global_idx:
                lo = mid + 1
            else:
                hi = mid
        chunk     = self._chunks[lo]
        local_idx = global_idx - chunk.global_start

        self._load_chunk(chunk)
        cd, cs = self._cached_cd, chunk.slices

        data = Data()
        for key in cs.keys():
            tensor = getattr(cd, key)
            s0     = cs[key][local_idx].item()
            s1     = cs[key][local_idx + 1].item()
            if key == 'edge_index':
                data[key] = tensor[:, s0:s1]
            else:
                data[key] = tensor[s0:s1]

        if self.transform:
            data = self.transform(data)
        return data


class ChunkSortedSampler(torch.utils.data.Sampler):
    """
    Groups indices by chunk then shuffles within each chunk.
    Ensures each chunk is loaded once and fully consumed before the next,
    giving O(n_chunks) I/O ops per epoch regardless of dataset size.
    """
    def __init__(self, dataset: PCQM4Mv2ChunkDataset, indices: torch.Tensor):
        self.dataset = dataset
        self.indices = indices.tolist()

    def __len__(self):
        return len(self.indices)

    def __iter__(self):
        # Group by chunk
        chunk_buckets: dict[int, list[int]] = {}
        for gi in self.indices:
            # Binary search for chunk id
            lo, hi = 0, len(self.dataset._chunks) - 1
            while lo < hi:
                mid = (lo + hi) // 2
                if self.dataset._chunks[mid].global_end <= gi:
                    lo = mid + 1
                else:
                    hi = mid
            chunk_buckets.setdefault(lo, []).append(gi)

        # Shuffle chunk order, shuffle within each chunk
        chunk_ids = list(chunk_buckets.keys())
        np.random.shuffle(chunk_ids)
        order = []
        for cid in chunk_ids:
            bucket = chunk_buckets[cid]
            np.random.shuffle(bucket)
            order.extend(bucket)
        return iter(order)

# ─────────────────────────────────────────────────────────────────────────────
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
GREEN = "\033[92m"; RED = "\033[91m"; RESET = "\033[0m"
print(f"[PCQM4M] Device: "
      f"{GREEN + torch.cuda.get_device_name(0) + RESET if device.type == 'cuda' else RED + 'CPU' + RESET}")


# ─────────────────────────────────────────────────────────────────────────────
# Virtual-node transform  (same as ogb_train.py)
# ─────────────────────────────────────────────────────────────────────────────

class VirtualNodeTransform:
    """
    Adds one virtual node connected bidirectionally to every real node.
    Gives every node global context after a single hop.
    Expected +3-5% MAE improvement on large molecular datasets.
    """
    def __call__(self, data):
        n   = data.num_nodes
        dev = data.edge_index.device if data.edge_index is not None else 'cpu'

        vn         = n
        real_nodes = torch.arange(n, dtype=torch.long, device=dev)
        vn_idx     = torch.full((n,), vn, dtype=torch.long, device=dev)

        new_edges = torch.stack([
            torch.cat([real_nodes, vn_idx]),
            torch.cat([vn_idx,     real_nodes])
        ], dim=0)

        if data.edge_index is not None and data.edge_index.numel() > 0:
            data.edge_index = torch.cat([data.edge_index, new_edges], dim=1)
        else:
            data.edge_index = new_edges

        if data.x is not None:
            vn_feat = torch.zeros(1, data.x.size(1),
                                  dtype=data.x.dtype, device=dev)
            data.x  = torch.cat([data.x, vn_feat], dim=0)
        else:
            data.x = torch.zeros(n + 1, 1, dtype=torch.float)

        data.num_nodes = n + 1
        return data


# ─────────────────────────────────────────────────────────────────────────────
# BGN wrapper for regression
# ─────────────────────────────────────────────────────────────────────────────

class BGNRegressor(nn.Module):
    """
    AtomEncoder + RBMGraphNet for regression.

    Differences from BGNMolHIV (classification):
      - No sigmoid on output; raw scalar is the HOMO-LUMO gap prediction
      - Loss: L1 (MAE), not BCE
      - num_classes = 1 (single continuous output)
    """

    def __init__(self, bgn_model: nn.Module, emb_dim: int):
        super().__init__()
        self.atom_encoder = AtomEncoder(emb_dim=emb_dim)
        self.bgn = bgn_model

    def forward(self, data):
        # [N, 9] Long → [N, emb_dim] Float
        data.x = self.atom_encoder(data.x)
        return self.bgn(data)          # [B, 1]

    def reset_parameters(self):
        for emb in self.atom_encoder.atom_embedding_list:
            nn.init.xavier_uniform_(emb.weight)
        self.bgn.reset_parameters()


# ─────────────────────────────────────────────────────────────────────────────
# Training / Evaluation
# ─────────────────────────────────────────────────────────────────────────────

def train_epoch(model, loader, optimizer):
    """
    One epoch of MAE training.

    Returns average MAE loss over the epoch.
    """
    model.train()
    total_loss = 0.0
    n_graphs   = 0

    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()

        pred = model(batch).view(-1)      # [B]
        y    = batch.y.float().view(-1)   # [B]

        loss = F.l1_loss(pred, y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item() * batch.num_graphs
        n_graphs   += batch.num_graphs

    return total_loss / n_graphs


@torch.no_grad()
def evaluate(model, loader, evaluator):
    """
    Evaluate MAE using the PCQM4Mv2 Evaluator.

    Returns mae : float  (lower is better)
    """
    model.eval()
    y_true_list = []
    y_pred_list = []

    for batch in loader:
        batch  = batch.to(device)
        pred   = model(batch).view(-1)
        y_true = batch.y.view(-1)

        y_true_list.append(y_true.cpu())
        y_pred_list.append(pred.cpu())

    y_true = torch.cat(y_true_list).numpy()
    y_pred = torch.cat(y_pred_list).numpy()

    result = evaluator.eval({'y_pred': y_pred, 'y_true': y_true})
    return result['mae']


@torch.no_grad()
def predict(model, loader):
    """
    Generate predictions on the (unlabelled) test-dev split.
    Returns a numpy array of shape [N] for leaderboard submission.
    """
    model.eval()
    preds = []
    for batch in loader:
        batch = batch.to(device)
        pred  = model(batch).view(-1)
        preds.append(pred.cpu())
    return torch.cat(preds).numpy()


# ─────────────────────────────────────────────────────────────────────────────
# Full training run
# ─────────────────────────────────────────────────────────────────────────────

def run_pcqm4m(
    hidden_dim        : int   = 256,
    num_layers        : int   = 5,
    readout           : str   = 'mean+max',
    dropout           : float = 0.0,
    k_steps           : int   = 1,
    alpha             : float = 0.1,
    residual          : float = 0.5,
    forward_sampling  : str   = 'sigmoid',
    backward_sampling : str   = 'sigmoid',
    use_jk            : bool  = True,
    # training
    epochs            : int   = 100,
    batch_size        : int   = 256,
    lr                : float = 1e-3,
    weight_decay      : float = 0.0,
    patience          : int   = 20,
    lr_decay_step     : int   = 30,
    lr_decay_gamma    : float = 0.25,
    seed              : int   = 42,
    # output
    results_dir       : str   = 'results/pcqm4m',
    save_test_preds   : bool  = True,
    verbose           : bool  = True,
    num_runs          : int   = 1,
):
    """
    Train BGN on PCQM4Mv2 and report validation MAE.

    Because the test-challenge labels are hidden, we report validation MAE.
    Optionally saves test-dev predictions for leaderboard submission.

    Notes on scale
    --------------
    PCQM4Mv2 has 3.74M training graphs.  With batch_size=256 there are
    ~14,600 batches per epoch.  Expect ~15–30 min per epoch on a single GPU.
    For a quick smoke test use --epochs 1 --num_runs 1.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    # ── Load dataset ──────────────────────────────────────────────────────────
    # PCQM4Mv2ChunkDataset: on-disk chunks, never loads >1 chunk at a time.
    # ChunkSortedSampler: sorts train indices by chunk → sequential I/O,
    #   only 1 chunk resident in RAM during training (~1.4 GB peak).
    root = os.path.join(_HERE, '..', 'data', 'pcqm4m')
    print(f"\n[PCQM4M] Loading PCQM4Mv2 (builds chunks on first run) …", flush=True)

    dataset   = PCQM4Mv2ChunkDataset(
        root=root,
        smiles2graph=_safe_smiles2graph,
        transform=VirtualNodeTransform(),
    )
    evaluator = PCQM4Mv2Evaluator()
    split_idx = dataset.get_idx_split()

    train_idx = split_idx['train']
    valid_idx = split_idx['valid']
    test_idx  = split_idx['test-dev']

    n_train = len(train_idx)
    n_val   = len(valid_idx)
    n_test  = len(test_idx)
    print(f"[PCQM4M] Train: {n_train:,}  |  Val: {n_val:,}  |  Test-dev: {n_test:,}",
          flush=True)

    # ChunkSortedSampler: processes chunks sequentially so only 1 is in RAM
    train_sampler = ChunkSortedSampler(dataset, train_idx)
    val_sampler   = ChunkSortedSampler(dataset, valid_idx)
    test_sampler  = ChunkSortedSampler(dataset, test_idx)

    # num_workers=0: chunk cache is per-process; workers each load own copies
    train_loader   = DataLoader(dataset, batch_size=batch_size,
                                sampler=train_sampler, num_workers=0)
    val_loader     = DataLoader(dataset, batch_size=batch_size,
                                sampler=val_sampler,   num_workers=0)
    testdev_loader = DataLoader(dataset, batch_size=batch_size,
                                sampler=test_sampler,  num_workers=0)

    # ── Build model ───────────────────────────────────────────────────────────
    # AtomEncoder output = hidden_dim → first RBM layer in_features = hidden_dim
    class _Proxy:
        num_features = hidden_dim
        num_classes  = 1            # single regression output

    val_maes  = []
    os.makedirs(results_dir, exist_ok=True)

    for run_idx in range(num_runs):
        print(f"\n{'─' * 60}")
        print(f"  Run {run_idx + 1} / {num_runs}")
        print(f"{'─' * 60}")

        torch.manual_seed(seed + run_idx)
        bgn = get_graph_model(
            'RBMGraphNet',
            _Proxy(),
            hidden_dim        = hidden_dim,
            num_layers        = num_layers,
            readout           = readout,
            dropout           = dropout,
            k_steps           = k_steps,
            alpha             = alpha,
            residual          = residual,
            forward_sampling  = forward_sampling,
            backward_sampling = backward_sampling,
            use_jk            = use_jk,
        )
        model = BGNRegressor(bgn, emb_dim=hidden_dim).to(device)
        model.reset_parameters()

        optimizer = torch.optim.Adam(
            model.parameters(), lr=lr, weight_decay=weight_decay
        )
        # Step-LR is standard for PCQM4Mv2 (decays LR at fixed epochs)
        scheduler = StepLR(optimizer, step_size=lr_decay_step,
                           gamma=lr_decay_gamma)

        best_val_mae  = float('inf')
        no_improve    = 0
        ema_val       = float('inf')
        ema_alpha     = 0.3

        for epoch in range(1, epochs + 1):
            t0          = time.perf_counter()
            train_mae   = train_epoch(model, train_loader, optimizer)
            val_mae     = evaluate(model, val_loader, evaluator)
            scheduler.step()

            # EMA-smoothed patience (regression: lower is better)
            if ema_val == float('inf'):
                ema_val = val_mae
            else:
                ema_val = ema_alpha * val_mae + (1 - ema_alpha) * ema_val

            if val_mae < best_val_mae:
                best_val_mae = val_mae
                no_improve   = 0
                # Save best model weights for this run
                best_state = {k: v.cpu().clone()
                              for k, v in model.state_dict().items()}
            elif ema_val > best_val_mae + 0.002:
                no_improve += 1

            elapsed = time.perf_counter() - t0
            if verbose and (epoch % 5 == 0 or epoch == 1):
                print(
                    f"  Ep {epoch:>3d}/{epochs} | "
                    f"Train MAE {train_mae:.4f} | "
                    f"Val MAE {val_mae:.4f} | "
                    f"Best Val {best_val_mae:.4f} | "
                    f"LR {optimizer.param_groups[0]['lr']:.2e} | "
                    f"{elapsed/60:.1f}min"
                )

            if patience > 0 and no_improve >= patience:
                print(f"  Early stopping at epoch {epoch}.")
                break

        val_maes.append(best_val_mae)
        print(f"\n  Run {run_idx + 1} done — Best Val MAE: {best_val_mae:.4f}")

        # ── Generate test-dev predictions (for leaderboard submission) ────────
        if save_test_preds:
            model.load_state_dict(best_state)
            model.to(device)
            test_preds = predict(model, testdev_loader)
            ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            pred_path  = os.path.join(
                results_dir,
                f"pcqm4m_testdev_run{run_idx+1}_{ts}.npz"
            )
            np.savez_compressed(pred_path, y_pred=test_preds)
            print(f"  Test-dev predictions saved → {pred_path}")
            print(f"  Submit with: evaluator.save_test_submission("
                  f"{{'y_pred': y_pred}}, '{results_dir}')")

    # ── Aggregate ─────────────────────────────────────────────────────────────
    mean_val = float(np.mean(val_maes))
    std_val  = float(np.std(val_maes))

    print(f"\n{'=' * 60}")
    print(f"  PCQM4Mv2  ({num_runs} run{'s' if num_runs > 1 else ''})")
    print(f"{'=' * 60}")
    print(f"  Val MAE  : {mean_val:.4f} ± {std_val:.4f}  (lower is better)")
    print(f"{'=' * 60}\n")

    ts          = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    result_path = os.path.join(
        results_dir,
        f"pcqm4m_h{hidden_dim}_L{num_layers}_k{k_steps}_{ts}.json"
    )
    results = {
        'dataset'   : 'PCQM4Mv2',
        'metric'    : 'mae',
        'note'      : 'lower is better',
        'num_runs'  : num_runs,
        'val_maes'  : val_maes,
        'mean_val'  : mean_val,
        'std_val'   : std_val,
        'config'    : {
            'hidden_dim': hidden_dim, 'num_layers': num_layers,
            'k_steps': k_steps, 'alpha': alpha, 'residual': residual,
            'dropout': dropout, 'readout': readout, 'use_jk': use_jk,
            'forward_sampling': forward_sampling,
            'epochs': epochs, 'batch_size': batch_size,
            'lr': lr, 'weight_decay': weight_decay,
            'lr_decay_step': lr_decay_step, 'lr_decay_gamma': lr_decay_gamma,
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
        description='BGN on PCQM4Mv2 (regression, MAE metric)'
    )
    p.add_argument('--config',            type=str,   default=None)
    p.add_argument('--hidden_dim',        type=int,   default=256)
    p.add_argument('--num_layers',        type=int,   default=5)
    p.add_argument('--readout',           type=str,   default='mean+max')
    p.add_argument('--dropout',           type=float, default=0.0)
    p.add_argument('--k_steps',           type=int,   default=1)
    p.add_argument('--alpha',             type=float, default=0.1)
    p.add_argument('--residual',          type=float, default=0.5)
    p.add_argument('--forward_sampling',  type=str,   default='sigmoid')
    p.add_argument('--backward_sampling', type=str,   default='sigmoid')
    p.add_argument('--use_jk',            action='store_true', default=True)
    p.add_argument('--epochs',            type=int,   default=100)
    p.add_argument('--batch_size',        type=int,   default=256)
    p.add_argument('--lr',                type=float, default=1e-3)
    p.add_argument('--weight_decay',      type=float, default=0.0)
    p.add_argument('--patience',          type=int,   default=20)
    p.add_argument('--lr_decay_step',     type=int,   default=30)
    p.add_argument('--lr_decay_gamma',    type=float, default=0.25)
    p.add_argument('--seed',              type=int,   default=42)
    p.add_argument('--num_runs',          type=int,   default=1)
    p.add_argument('--results_dir',       type=str,   default='results/pcqm4m')
    p.add_argument('--no_save_test_preds',action='store_true')
    p.add_argument('--verbose',           action='store_true', default=True)
    return p


if __name__ == '__main__':
    args = build_parser().parse_args()
    cfg  = vars(args)

    if args.config:
        with open(args.config) as f:
            cfg.update(json.load(f))

    run_pcqm4m(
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
        lr_decay_step     = cfg['lr_decay_step'],
        lr_decay_gamma    = cfg['lr_decay_gamma'],
        seed              = cfg['seed'],
        num_runs          = cfg['num_runs'],
        results_dir       = cfg['results_dir'],
        save_test_preds   = not cfg.get('no_save_test_preds', False),
        verbose           = cfg['verbose'],
    )
