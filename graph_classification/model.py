"""
RBM Graph Classification Models
=================================
Adapts the node-level RBMContrastiveDivergenceLayer to graph classification
by adding a differentiable graph-level readout on top of the RBM message-
passing layers.

Architecture (RBMGraphNet)
--------------------------
  Input node features  x  ∈ R^{N x d_in}
       ↓
  [RBMContrastiveDivergenceLayer] × L          (node embeddings)
       ↓
  Graph Readout  (mean + max concatenation, or sum)
       ↓  R^{2·d_hidden}  (or R^{d_hidden} for sum)
  MLP classifier  (Linear → BN → ReLU → Dropout → Linear)
       ↓  R^{num_classes}

The RBM layers are imported directly from the sibling experiments/ package
via a sys.path insertion so that no code is duplicated.
"""

import sys
import os

# ── Make the sibling 'experiments/' package importable ──────────────────────
_HERE = os.path.dirname(os.path.abspath(__file__))
_EXPERIMENTS = os.path.join(_HERE, '..', 'experiments')
if _EXPERIMENTS not in sys.path:
    sys.path.insert(0, _EXPERIMENTS)

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import global_mean_pool, global_add_pool, global_max_pool

from rbm import RBMContrastiveDivergenceLayer  # from experiments/rbm.py


# ─────────────────────────────────────────────────────────────────────────────
# Graph-level readout options
# ─────────────────────────────────────────────────────────────────────────────

def graph_readout(x, batch, mode: str = 'mean+max'):
    """
    Aggregate node embeddings into a single graph vector.

    Args:
        x     : Node embeddings  [N_total, d]
        batch : Graph assignment  [N_total]  (from DataLoader batching)
        mode  : One of 'mean', 'sum', 'max', 'mean+max'

    Returns:
        graph_emb : [B, d]  or  [B, 2d]  (if mode=='mean+max')
    """
    if mode == 'mean':
        return global_mean_pool(x, batch)
    elif mode == 'sum':
        return global_add_pool(x, batch)
    elif mode == 'max':
        return global_max_pool(x, batch)
    elif mode == 'mean+max':
        return torch.cat([global_mean_pool(x, batch),
                          global_max_pool(x, batch)], dim=-1)
    else:
        raise ValueError(f"Unknown readout mode: {mode}")


# ─────────────────────────────────────────────────────────────────────────────
# Main model
# ─────────────────────────────────────────────────────────────────────────────

class RBMGraphNet(nn.Module):
    """
    Graph classification network built on RBMContrastiveDivergenceLayer.

    Parameters
    ----------
    num_features : int
        Dimensionality of input node features.
    num_classes : int
        Number of graph classes.
    hidden_dim : int
        Hidden dimension for all RBM layers.
    num_layers : int
        Number of RBM message-passing layers (≥ 1).
    readout : str
        Graph readout strategy: 'mean', 'sum', 'max', 'mean+max'.
    dropout : float
        Dropout probability applied inside RBM layers and the MLP head.
    k_steps : int
        Number of Gibbs steps for contrastive divergence (CD-k).
    alpha : float
        Self-loop weight in symmetric neighbour aggregation.
    residual : float
        Residual weight blending original and aggregated features.
    forward_sampling : str
        Sampling method for the hidden RBM pass ('gumbel_softmax', etc.).
    backward_sampling : str
        Sampling method for the visible RBM pass ('sigmoid', etc.).
    use_jk : bool
        If True, use Jumping Knowledge — concatenate embeddings from all
        layers before readout (improves expressiveness on deeper nets).
    """

    def __init__(
        self,
        num_features: int,
        num_classes: int,
        hidden_dim: int = 64,
        num_layers: int = 3,
        readout: str = 'mean+max',
        dropout: float = 0.5,
        k_steps: int = 1,
        alpha: float = 0.1,
        residual: float = 0.5,
        forward_sampling: str = 'gumbel_softmax',
        backward_sampling: str = 'sigmoid',
        use_jk: bool = False,
    ):
        super().__init__()

        if num_layers < 1:
            raise ValueError("num_layers must be >= 1")

        self.num_layers = num_layers
        self.readout_mode = readout
        self.use_jk = use_jk
        self.dropout_p = dropout

        # ── RBM layers ────────────────────────────────────────────────────
        self.rbm_layers = nn.ModuleList()

        # First layer: in_features → hidden_dim
        self.rbm_layers.append(
            RBMContrastiveDivergenceLayer(
                in_features=num_features,
                out_features=hidden_dim,
                k_steps=k_steps,
                dropout=dropout,
                alpha=alpha,
                residual=residual,
                forward_sampling=forward_sampling,
                backward_sampling=backward_sampling,
                use_batch_norm=True,
                temperature=0.5,
            )
        )

        # Intermediate layers: hidden_dim → hidden_dim
        for _ in range(num_layers - 1):
            self.rbm_layers.append(
                RBMContrastiveDivergenceLayer(
                    in_features=hidden_dim,
                    out_features=hidden_dim,
                    k_steps=k_steps,
                    dropout=dropout / 2,
                    alpha=alpha,
                    residual=residual,
                    forward_sampling=forward_sampling,
                    backward_sampling=backward_sampling,
                    use_batch_norm=True,
                    temperature=0.5,
                )
            )

        # ── Jumping Knowledge aggregation (optional) ─────────────────────
        # If use_jk: we collect embeddings from every layer and concat them
        # before passing to the readout.
        if use_jk:
            jk_in = hidden_dim * num_layers
        else:
            jk_in = hidden_dim

        # ── Graph-level readout dimension ─────────────────────────────────
        readout_dim = jk_in * 2 if readout == 'mean+max' else jk_in

        # ── MLP classification head ───────────────────────────────────────
        mlp_hidden = max(readout_dim // 2, num_classes * 2)
        self.classifier = nn.Sequential(
            nn.Linear(readout_dim, mlp_hidden),
            nn.BatchNorm1d(mlp_hidden),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Linear(mlp_hidden, num_classes),
        )

        self._init_weights()

    # ── Weight initialisation ─────────────────────────────────────────────
    def _init_weights(self):
        for m in self.classifier:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=1.0)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def reset_parameters(self):
        """Re-initialise all parameters (called at the start of each run)."""
        for layer in self.rbm_layers:
            layer.reset_parameters()
        self._init_weights()
        for m in self.classifier:
            if hasattr(m, 'reset_parameters'):
                m.reset_parameters()

    # ── Forward pass ─────────────────────────────────────────────────────
    def forward(self, data):
        """
        Args:
            data: torch_geometric.data.Batch
                  .x          [N_total, d_in]
                  .edge_index  [2, E_total]
                  .batch       [N_total]  graph assignment

        Returns:
            logits: [B, num_classes]  (raw, before softmax)
        """
        x, edge_index, batch = data.x, data.edge_index, data.batch

        layer_outputs = []

        for i, rbm_layer in enumerate(self.rbm_layers):
            x = rbm_layer(x, edge_index)

            if i < self.num_layers - 1:
                x = F.elu(x)

            if self.use_jk:
                layer_outputs.append(x)

        # Jumping Knowledge: concatenate all layer outputs
        if self.use_jk:
            x = torch.cat(layer_outputs, dim=-1)

        # Graph-level readout: aggregate node embeddings → graph embedding
        graph_emb = graph_readout(x, batch, mode=self.readout_mode)

        # MLP classifier
        logits = self.classifier(graph_emb)
        return logits

    # ── Convenience ──────────────────────────────────────────────────────
    def get_num_params(self):
        return sum(p.numel() for p in self.parameters())

    def print_model_stats(self):
        total = self.get_num_params()
        print("=" * 60)
        print(f"{'RBMGraphNet':^60}")
        print("=" * 60)
        print(f"Total Params   : {total:,}")
        print(f"RBM layers     : {self.num_layers}")
        print(f"Readout        : {self.readout_mode}")
        print(f"Jumping Know.  : {self.use_jk}")
        print("=" * 60)


# ─────────────────────────────────────────────────────────────────────────────
# Factory function (mirrors experiments/rbm.py::get_model interface)
# ─────────────────────────────────────────────────────────────────────────────

def get_graph_model(model_name: str, dataset, **kwargs) -> nn.Module:
    """
    Instantiate a graph classification model by name.

    Supported model names:
        'RBMGraphNet'   – RBM-based graph net (default, main contribution)

    Args:
        model_name : Model identifier string.
        dataset    : A graph dataset with .num_features and .num_classes attrs.
        **kwargs   : Forwarded to the model constructor.

    Returns:
        An nn.Module instance.
    """
    num_features = dataset.num_features
    num_classes  = dataset.num_classes

    if model_name == 'RBMGraphNet':
        model = RBMGraphNet(
            num_features=num_features,
            num_classes=num_classes,
            hidden_dim=kwargs.get('hidden_dim', 64),
            num_layers=kwargs.get('num_layers', 3),
            readout=kwargs.get('readout', 'mean+max'),
            dropout=kwargs.get('dropout', 0.5),
            k_steps=kwargs.get('k_steps', 1),
            alpha=kwargs.get('alpha', 0.1),
            residual=kwargs.get('residual', 0.5),
            forward_sampling=kwargs.get('forward_sampling', 'gumbel_softmax'),
            backward_sampling=kwargs.get('backward_sampling', 'sigmoid'),
            use_jk=kwargs.get('use_jk', False),
        )
        model.print_model_stats()
        return model

    else:
        raise ValueError(
            f"Unknown graph model name: '{model_name}'. "
            f"Available: ['RBMGraphNet']"
        )


if __name__ == '__main__':
    # Minimal smoke test
    import torch
    from torch_geometric.data import Data, Batch

    class _FakeDataset:
        num_features = 7
        num_classes  = 2

    model = get_graph_model('RBMGraphNet', _FakeDataset(), hidden_dim=32, num_layers=2)
    model.eval()

    # Two tiny graphs
    g1 = Data(x=torch.randn(5, 7),
              edge_index=torch.tensor([[0,1,1,2],[1,0,2,1]]),
              y=torch.tensor([0]))
    g2 = Data(x=torch.randn(8, 7),
              edge_index=torch.tensor([[0,1,2,3],[1,2,3,0]]),
              y=torch.tensor([1]))
    batch = Batch.from_data_list([g1, g2])

    logits = model(batch)
    print(f"Output shape: {logits.shape}")   # expected: [2, 2]
    print(f"Logits: {logits}")
    print("Smoke test passed!")
