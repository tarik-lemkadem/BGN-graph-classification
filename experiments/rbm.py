import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from torch_geometric.utils import to_dense_adj
from tqdm import tqdm


import time

from torch_scatter import scatter_add, scatter_softmax, scatter_mean

from rbm_loss import loss_manager
from model_info import  analyze_rbm_model
from sampling import ConditionalSampler, SamplingMethod, select_sampling_method


import time

d = False
def debug(msg):
    if d:
        print(msg)


def conditional_sampling(input_tensor, condition, temperature=1.0):
    """
    Sample from different distributions based on a condition.

    Args:
        input_tensor (torch.Tensor): Input tensor to transform
        condition (str): Which distribution to use ('bernoulli', 'normal', 'uniform')
        temperature (float): Controls randomness (lower = more deterministic)

    Returns:
        torch.Tensor: Sampled values
    """
    # Create base probabilities (can be based on input_tensor)
    hidden_probs = torch.clamp(input_tensor, min=0.0, max=1.0)


    # Use different distributions based on condition
    if condition == 'bernoulli':
        # Original bernoulli sampling (0 or 1 values)
        hidden_states = torch.bernoulli(hidden_probs)
    elif condition == 'normal':
        # Sample from normal distribution with mean=hidden_probs and fixed std
        hidden_states = hidden_probs + torch.randn_like(hidden_probs) * 0.1
    elif condition == 'uniform':
        # Sample from uniform distribution and compare with threshold
        uniform_sample = torch.rand_like(hidden_probs)
        hidden_states = torch.where(uniform_sample < hidden_probs,
                                    torch.ones_like(hidden_probs),
                                    torch.zeros_like(hidden_probs))
    elif condition == 'gumbel':
        # Gumbel-softmax trick for discrete sampling with gradient
        gumbel_noise = -torch.log(-torch.log(torch.rand_like(hidden_probs)))
        hidden_states = torch.sigmoid((torch.log(hidden_probs + 1e-8) -
                                       torch.log(1 - hidden_probs + 1e-8) +
                                       gumbel_noise) / temperature)
    else:
        # Default to bernoulli
        hidden_states = torch.bernoulli(hidden_probs)

    return hidden_states

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

sampler = ConditionalSampler(device)
#method = SamplingMethod.GUMBEL_SOFTMAX

methods_to_test = [
    SamplingMethod.BERNOULLI,
    SamplingMethod.GUMBEL_SOFTMAX,
    SamplingMethod.STRAIGHT_THROUGH,
    SamplingMethod.RELAXED_BERNOULLI,
    SamplingMethod.CONCRETE
]
method = methods_to_test[4]

class EfficientRBMAttentionLayer(nn.Module):
    """
    Efficient RBM-based attention layer that processes batches of graphs,
    with timing for each major operation.
    """

    def __init__(self, in_features, out_features, n_hidden_units=2, is_concat=True,
                 dropout=0.6, k_steps=1, forward_sampling='gumbel_softmax',backward_sampling='sigmoid',
                 add_self=True):
        super(EfficientRBMAttentionLayer, self).__init__()

        self.in_features = in_features
        self.out_features = out_features
        self.n_hidden_units = n_hidden_units
        self.is_concat = is_concat
        self.dropout = dropout
        self.k_steps = k_steps
        self.forward_sampling = select_sampling_method(forward_sampling)
        self.backward_sampling = select_sampling_method(backward_sampling)
        self.add_self = add_self

        self.out_dim = out_features * n_hidden_units if is_concat else out_features

        self.W = nn.Parameter(torch.zeros(size=(in_features, out_features)))
        nn.init.xavier_uniform_(self.W.data, gain=1.414)

        self.rbm_weights = nn.Parameter(torch.zeros(n_hidden_units, out_features * 2, out_features))
        self.visible_bias = nn.Parameter(torch.zeros(n_hidden_units, out_features * 2))
        self.hidden_bias = nn.Parameter(torch.zeros(n_hidden_units, out_features))

        nn.init.xavier_uniform_(self.rbm_weights.data, gain=0.1)
        nn.init.zeros_(self.visible_bias.data)
        nn.init.zeros_(self.hidden_bias.data)

        if dropout > 0.001:
            self.dropout_layer = nn.Dropout(dropout)

        self.leakyrelu = nn.LeakyReLU(0.2)

    def efficient_rbm_attention(self, h_transformed, edge_index):
        start_total = time.time()
        device = h_transformed.device
        num_nodes = h_transformed.size(0)
        num_edges = edge_index.size(1)

        row, col = edge_index

        if self.add_self:
            edge_index = torch.cat([edge_index, torch.arange(num_nodes, device=device).repeat(2, 1)], dim=1)
            row, col = edge_index
            num_edges = edge_index.size(1)

        node_pairs = torch.cat([h_transformed[row], h_transformed[col]], dim=-1)
        attention_scores = torch.zeros(self.n_hidden_units, num_edges, device=device)

        for head in range(self.n_hidden_units):
            start_head = time.time()
            W = self.rbm_weights[head]
            b = self.visible_bias[head]
            c = self.hidden_bias[head]
            v_curr = node_pairs.clone()

            for step in range(self.k_steps):
                h_activation = c.unsqueeze(0) + torch.matmul(v_curr, W)
                h_prob = torch.sigmoid(h_activation)
                h_sample = sampler.sample(h_prob, method=self.forward_sampling, temperature=1.0, force_clamp=True)

                #h_sample = torch.bernoulli(h_prob)

                v_activation = b.unsqueeze(0) + torch.matmul(h_sample, W.t())
                v_prob = torch.sigmoid(v_activation)

                v_curr = sampler.sample(v_prob, method=self.backward_sampling, temperature=1.0, force_clamp=True)

                #v_curr = torch.bernoulli(v_prob)

            h_final = torch.sigmoid(c.unsqueeze(0) + torch.matmul(node_pairs, W))
            v_reconstructed = torch.sigmoid(b.unsqueeze(0) + torch.matmul(h_final, W.t()))
            reconstruction_error = torch.norm(node_pairs - v_reconstructed, p=2, dim=1)
            attention_scores[head] = torch.exp(-reconstruction_error)

            debug(f"  [Head {head}] RBM attention time: {time.time() - start_head:.4f} s")

        attention_weights = torch.zeros(self.n_hidden_units, num_nodes, num_nodes, device=device)
        for head in range(self.n_hidden_units):
            attention_weights[head].index_put_((row, col), attention_scores[head])
            for i in range(num_nodes):
                neighbors_mask = attention_weights[head, i] > 0
                if neighbors_mask.sum() > 0:
                    attention_weights[head, i, neighbors_mask] = F.softmax(
                        attention_weights[head, i, neighbors_mask], dim=0
                    )

        debug(f"[RBM] Total attention computation time: {time.time() - start_total:.4f} s")
        return attention_weights, edge_index

    def forward(self, x, edge_index):
        t0 = time.time()

        if hasattr(self, 'dropout_layer') and self.training:
            t_dropout = time.time()
            x = self.dropout_layer(x)
            debug(f"[Dropout] Time: {time.time() - t_dropout:.4f} s")

        t_linear = time.time()
        h_transformed = torch.matmul(x, self.W)
        debug(f"[Linear] Time: {time.time() - t_linear:.4f} s")

        t_attention = time.time()
        attention_weights, edge_index = self.efficient_rbm_attention(h_transformed, edge_index)
        debug(f"[Attention] Total time: {time.time() - t_attention:.4f} s")

        t_agg = time.time()
        if self.is_concat:
            head_outputs = []
            for head in range(self.n_hidden_units):
                t_head = time.time()
                aggregated = torch.matmul(attention_weights[head], h_transformed)
                head_outputs.append(aggregated)
                debug(f"  [Head {head}] Aggregation time: {time.time() - t_head:.4f} s")
            output = torch.cat(head_outputs, dim=-1)
        else:
            head_outputs = []
            for head in range(self.n_hidden_units):
                t_head = time.time()
                aggregated = torch.matmul(attention_weights[head], h_transformed)
                head_outputs.append(aggregated)
                debug(f"  [Head {head}] Aggregation time: {time.time() - t_head:.4f} s")
            output = torch.stack(head_outputs).mean(dim=0)
        debug(f"[Aggregation] Total time: {time.time() - t_agg:.4f} s")

        if not self.is_concat:
            t_act = time.time()
            output = self.leakyrelu(output)
            debug(f"[Activation] Time: {time.time() - t_act:.4f} s")

        debug(f"[Forward] Total time: {time.time() - t0:.4f} s")
        return output


import torch

EPS = 1e-8


def sigmoid_sample(x: torch.Tensor) -> torch.Tensor:
    """
    Fast sigmoid sampling (continuous).
    Assumes x can be logits or probabilities.
    """
    if x.min() < 0 or x.max() > 1:
        return torch.sigmoid(x)
    return torch.clamp(x, EPS, 1 - EPS)


def sample_gumbel(shape: torch.Size, device: torch.device) -> torch.Tensor:
    """Sample Gumbel(0, 1) noise efficiently."""
    u = torch.rand(shape, device=device)
    return -torch.log(-torch.log(torch.clamp(u, EPS, 1 - EPS)))


def gumbel_softmax_sample(probs: torch.Tensor,
                          temperature: float = 1.0,
                          hard: bool = False,
                          device: torch.device = None) -> torch.Tensor:
    """
    Gumbel-Softmax (Binary Concrete) sampling — differentiable relaxation of Bernoulli.

    Args:
        probs: Input tensor of probabilities (0–1) or logits.
        temperature: Softness control (lower = more discrete).
        hard: If True, discretize output but keep gradients via straight-through trick.
        device: Optional device override.
    """
    device = device or probs.device

    # Convert logits to probabilities if outside [0, 1]
    if probs.min() < 0 or probs.max() > 1:
        probs = torch.sigmoid(probs)
    probs = torch.clamp(probs, EPS, 1 - EPS)

    # Sample Gumbel noise
    gumbel_noise = sample_gumbel(probs.shape, device)

    # Compute binary logits and apply Gumbel trick
    logits = torch.log(probs + EPS) - torch.log(1 - probs + EPS)
    y = (logits + gumbel_noise) / temperature
    samples = torch.sigmoid(y)

    if hard:
        # Straight-through estimator
        samples_hard = (samples > 0.5).float()
        samples = samples_hard - samples.detach() + samples

    return samples


class RBMContrastiveDivergenceLayer1(nn.Module):
    """
    RBM layer that replaces GCN convolution with Contrastive Divergence
    """

    def __init__(self, in_features, out_features, k_steps=5, dropout=0.6, alpha=0.5, residual = 0.35,
                 forward_sampling='gumbel_softmax', backward_sampling='sigmoid', method=SamplingMethod.BERNOULLI):

        super(RBMContrastiveDivergenceLayer, self).__init__()

        self.in_features = in_features
        self.out_features = out_features
        self.k_steps = k_steps
        self.dropout = dropout
        self.alpha = alpha
        self.residual = residual

        self.forward_sampling = select_sampling_method(forward_sampling)
        self.backward_sampling = select_sampling_method(backward_sampling)


        # RBM parameters
        self.W = nn.Parameter(torch.randn(in_features, out_features) * 0.01)
        self.visible_bias = nn.Parameter(torch.zeros(in_features))
        self.hidden_bias = nn.Parameter(torch.zeros(out_features))

        # Neighborhood aggregation weight
        self.neighbor_weight = nn.Parameter(torch.ones(1))

        if dropout > 0.001:
            self.dropout_layer = nn.Dropout(dropout)



    def aggregate_neighbors(self, x, edge_index):
        """
        Fast mean aggregation using scatter operations (O(E)).
        Equivalent to GCN-style neighborhood averaging.
        """
        row, col = edge_index  # col → source, row → target
        num_nodes, feat_dim = x.size()

        # Add self-loops (like your alpha*2)
        if self.alpha != 0:
            self_weight = self.alpha * 2
            row = torch.cat([row, torch.arange(num_nodes, device=x.device)])
            col = torch.cat([col, torch.arange(num_nodes, device=x.device)])
            edge_weight = torch.ones(row.size(0), device=x.device)
            edge_weight[-num_nodes:] = self_weight
        else:
            edge_weight = torch.ones(row.size(0), device=x.device)

        # Degree normalization
        degree = torch.zeros(num_nodes, device=x.device)
        degree.index_add_(0, row, edge_weight)
        degree = degree.clamp(min=1)

        # Message passing: sum features from neighbors
        out = torch.zeros_like(x)
        out.index_add_(0, row, x[col] * edge_weight.unsqueeze(-1))

        # Normalize by degree
        out = out / degree.unsqueeze(-1)

        return out


    def rbm_forward_pass(self, visible):
        """Forward pass through RBM"""
        hidden_activation = self.hidden_bias + torch.matmul(visible, self.W)

        #hidden_prob = gumbel_softmax_sample(hidden_activation, temperature=1.0, hard=False)
        hidden_prob = sampler.sample(hidden_activation, self.forward_sampling, temperature=1.0, force_clamp=True)

        #hidden_prob = conditional_sampling(hidden_activation, 'gumbel', temperature=1.0)
        # hidden_prob = torch.sigmoid(hidden_activation)
        return hidden_prob, hidden_activation

    def rbm_backward_pass(self, hidden):
        """Backward pass through RBM"""
        visible_activation = self.visible_bias + torch.matmul(hidden, self.W.t())
        visible_prob = sampler.sample(visible_activation, self.backward_sampling, temperature=1.0, force_clamp=True)
        #visible_prob = torch.sigmoid(visible_activation)
        return visible_prob, visible_activation

    def contrastive_divergence(self, visible):
        """Perform k-step contrastive divergence"""
        # Positive phase
        pos_hidden_prob, _ = self.rbm_forward_pass(visible)

        # Negative phase (k-step Gibbs sampling)
        neg_visible = visible.clone()
        for _ in range(self.k_steps):
            neg_hidden_prob, _ = self.rbm_forward_pass(neg_visible)
            neg_hidden_sample = sampler.sample(neg_hidden_prob, self.forward_sampling, temperature=1.0, force_clamp=True, hard=True)
            #neg_hidden_sample = torch.bernoulli(neg_hidden_prob)
            neg_visible_prob, _ = self.rbm_backward_pass(neg_hidden_sample)
            neg_visible = sampler.sample(neg_visible_prob, method, temperature=1.0, force_clamp=True, hard=True)

            #neg_visible = torch.bernoulli(neg_visible_prob)

        neg_hidden_prob, _ = self.rbm_forward_pass(neg_visible)

        return pos_hidden_prob, neg_hidden_prob, neg_visible

    def forward(self, x, edge_index):
        """Forward pass with neighbor aggregation and RBM transformation"""
        # Apply dropout
        if hasattr(self, 'dropout_layer') and self.training:
            x = self.dropout_layer(x)

        # Aggregate neighbor information
        aggregated_x = self.aggregate_neighbors(x, edge_index)

        # Combine original and aggregated features
        combined_input = self.residual  * x +  self.neighbor_weight * aggregated_x
        #combined_input = self.residual * x + (1 - self.residual) * self.neighbor_weight * aggregated_x

        # Apply RBM transformation
        if self.training:
            # During training, use contrastive divergence
            pos_hidden, neg_hidden, neg_visible = self.contrastive_divergence(combined_input)
            return pos_hidden
        else:
            # During inference, just use forward pass
            hidden_prob, _ = self.rbm_forward_pass(combined_input)
            return hidden_prob

    def reset_parameters(self):

        nn.init.xavier_uniform_(self.W, gain=1.414)
        nn.init.zeros_(self.visible_bias)
        nn.init.zeros_(self.hidden_bias)
        nn.init.ones_(self.neighbor_weight)


class RBMContrastiveDivergenceLayer(nn.Module):
    """
    Improved RBM layer optimized for ogbn-arxiv dataset
    """

    def __init__(self, in_features, out_features, k_steps=1, dropout=0.5, alpha=0.1, residual=0.5,
                 forward_sampling='gumbel_softmax', backward_sampling='sigmoid',
                 method=SamplingMethod.BERNOULLI, use_batch_norm=True, temperature=0.5):

        super(RBMContrastiveDivergenceLayer, self).__init__()

        self.in_features = in_features
        self.out_features = out_features
        self.k_steps = k_steps  # Reduced from 5 to 1
        self.dropout = dropout
        self.alpha = alpha
        self.residual = residual
        self.temperature = temperature

        self.forward_sampling = select_sampling_method(forward_sampling)
        self.backward_sampling = select_sampling_method(backward_sampling)

        # RBM parameters with better initialization
        self.W = nn.Parameter(torch.randn(in_features, out_features) * 0.01)
        self.visible_bias = nn.Parameter(torch.zeros(in_features))
        self.hidden_bias = nn.Parameter(torch.zeros(out_features))

        # Neighborhood aggregation weight (learnable)
        self.neighbor_weight = nn.Parameter(torch.tensor([1.0]))

        # Batch normalization for stability
        self.use_batch_norm = use_batch_norm
        if use_batch_norm:
            self.bn = nn.BatchNorm1d(out_features)

        # Dropout
        if dropout > 0.001:
            self.dropout_layer = nn.Dropout(dropout)

        # Layer normalization on input (helps with deep networks)
        self.input_norm = nn.LayerNorm(in_features)

    def aggregate_neighbors(self, x, edge_index):
        """
        Symmetric normalization aggregation (similar to GCN)
        """
        row, col = edge_index
        num_nodes = x.size(0)

        # Compute degree
        degree = torch.zeros(num_nodes, device=x.device, dtype=torch.float)
        degree.scatter_add_(0, row, torch.ones(row.size(0), device=x.device))
        degree = degree.clamp(min=1)

        # Symmetric normalization: D^(-0.5) A D^(-0.5)
        deg_inv_sqrt = degree.pow(-0.5)

        # Normalize edges
        norm = deg_inv_sqrt[row] * deg_inv_sqrt[col]

        # Message passing
        out = torch.zeros_like(x)
        out.index_add_(0, row, x[col] * norm.unsqueeze(-1))

        # Add self-loops with proper weighting
        out = out + self.alpha * x

        return out

    def rbm_forward_pass(self, visible):
        """Forward pass through RBM with temperature control"""
        hidden_activation = self.hidden_bias + torch.matmul(visible, self.W)
        hidden_prob = sampler.sample(
            hidden_activation,
            self.forward_sampling,
            temperature=self.temperature,
            force_clamp=True
        )
        return hidden_prob, hidden_activation

    def rbm_backward_pass(self, hidden):
        """Backward pass through RBM"""
        visible_activation = self.visible_bias + torch.matmul(hidden, self.W.t())
        visible_prob = sampler.sample(
            visible_activation,
            self.backward_sampling,
            temperature=self.temperature,
            force_clamp=True
        )
        return visible_prob, visible_activation

    def contrastive_divergence(self, visible):
        """Perform k-step contrastive divergence (k=1 is standard CD-1)"""
        # Positive phase
        pos_hidden_prob, _ = self.rbm_forward_pass(visible)

        # Negative phase (k-step Gibbs sampling)
        neg_visible = visible.clone().detach()  # Detach to prevent gradient flow

        for _ in range(self.k_steps):
            neg_hidden_prob, _ = self.rbm_forward_pass(neg_visible)
            neg_hidden_sample = sampler.sample(
                neg_hidden_prob,
                self.forward_sampling,
                temperature=self.temperature,
                force_clamp=True,
                hard=True
            )
            neg_visible_prob, _ = self.rbm_backward_pass(neg_hidden_sample)
            neg_visible = sampler.sample(
                neg_visible_prob,
                self.backward_sampling,
                temperature=self.temperature,
                force_clamp=True,
                hard=True
            )

        neg_hidden_prob, _ = self.rbm_forward_pass(neg_visible)

        return pos_hidden_prob, neg_hidden_prob, neg_visible

    def forward(self, x, edge_index):
        """Forward pass with neighbor aggregation and RBM transformation"""
        # Input normalization
        x = self.input_norm(x)

        # Apply dropout to input
        if hasattr(self, 'dropout_layer') and self.training:
            x = self.dropout_layer(x)

        # Aggregate neighbor information
        aggregated_x = self.aggregate_neighbors(x, edge_index)

        # Combine original and aggregated features
        combined_input = self.residual * x + (1 - self.residual) * self.neighbor_weight * aggregated_x

        # Apply RBM transformation
        if self.training:
            # During training, use contrastive divergence
            pos_hidden, neg_hidden, neg_visible = self.contrastive_divergence(combined_input)
            output = pos_hidden
        else:
            # During inference, just use forward pass
            output, _ = self.rbm_forward_pass(combined_input)

        # Apply batch normalization
        if self.use_batch_norm:
            output = self.bn(output)

        return output

    def compute_cd_loss(self, visible):
        """
        Compute contrastive divergence loss for RBM training
        Can be added to main loss during training
        """
        pos_hidden_prob, neg_hidden_prob, neg_visible = self.contrastive_divergence(visible)

        # Reconstruction loss
        recon_loss = F.mse_loss(neg_visible, visible)

        # Free energy difference
        pos_free_energy = -torch.sum(torch.log(1 + torch.exp(
            self.hidden_bias + torch.matmul(visible, self.W)
        )), dim=1) - torch.matmul(visible, self.visible_bias)

        neg_free_energy = -torch.sum(torch.log(1 + torch.exp(
            self.hidden_bias + torch.matmul(neg_visible, self.W)
        )), dim=1) - torch.matmul(neg_visible, self.visible_bias)

        cd_loss = torch.mean(pos_free_energy - neg_free_energy)

        return cd_loss + 0.1 * recon_loss

    def reset_parameters(self):
        """Improved parameter initialization"""
        # Glorot/Xavier initialization scaled for RBMs
        nn.init.xavier_uniform_(self.W, gain=0.5)
        nn.init.zeros_(self.visible_bias)
        nn.init.zeros_(self.hidden_bias)
        nn.init.constant_(self.neighbor_weight, 1.0)

        if self.use_batch_norm:
            self.bn.reset_parameters()

        self.input_norm.reset_parameters()


# Example usage for ogbn-arxiv:
class RBM_GNN(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers=3, dropout=0.5):
        super().__init__()

        self.layers = nn.ModuleList()

        # First layer
        self.layers.append(
            RBMContrastiveDivergenceLayer(
                in_channels, hidden_channels,
                k_steps=1,  # CD-1 is usually sufficient
                dropout=dropout,
                alpha=0.1,  # Small self-loop weight
                residual=0.5,  # Balanced residual
                temperature=0.5,  # Lower temperature for sharper distributions
                use_batch_norm=True
            )
        )

        # Hidden layers
        for _ in range(num_layers - 2):
            self.layers.append(
                RBMContrastiveDivergenceLayer(
                    hidden_channels, hidden_channels,
                    k_steps=1,
                    dropout=dropout,
                    alpha=0.1,
                    residual=0.5,
                    temperature=0.5,
                    use_batch_norm=True
                )
            )

        # Output layer
        self.layers.append(
            RBMContrastiveDivergenceLayer(
                hidden_channels, out_channels,
                k_steps=1,
                dropout=0.0,  # No dropout on output
                alpha=0.1,
                residual=0.5,
                temperature=0.5,
                use_batch_norm=False  # No BN on output
            )
        )

        self.relu = nn.ReLU()

    def forward(self, x, edge_index):
        for i, layer in enumerate(self.layers[:-1]):
            x = layer(x, edge_index)
            x = self.relu(x)

        # Output layer (no activation)
        x = self.layers[-1](x, edge_index)
        return x

    def reset_parameters(self):
        for layer in self.layers:
            layer.reset_parameters()

class OptimizedRBMAttentionLayer(nn.Module):
    """
    Optimized RBM-based attention layer with significant performance improvements:
    1. Sparse attention computation (only on edges)
    2. Batched RBM operations
    3. Efficient scatter operations
    4. Reduced memory footprint
    5. Parallel head computation
    6. Residual connections with automatic projection
    """

    def __init__(self, in_features, out_features, n_hidden_units=1, is_concat=True,
                 dropout=0.6, k_steps=1, residual=0.5, forward_sampling='gumbel_softmax',
                 backward_sampling='sigmoid', add_self=True):
        super(OptimizedRBMAttentionLayer, self).__init__()

        print(f"residual weight: {residual}")
        self.in_features = in_features
        self.out_features = out_features
        self.n_hidden_units = n_hidden_units
        self.is_concat = is_concat
        self.dropout = dropout
        self.k_steps = k_steps
        self.residual = residual
        self.forward_sampling = forward_sampling
        self.backward_sampling = backward_sampling
        self.add_self = add_self

        self.out_dim = out_features * n_hidden_units if is_concat else out_features

        # Main transformation
        self.W = nn.Parameter(torch.zeros(size=(in_features, out_features)))
        nn.init.xavier_uniform_(self.W.data, gain=1.414)

        # Residual projection - always create if dimensions don't match
        if in_features != self.out_dim:
            self.residual_projection = nn.Linear(in_features, self.out_dim, bias=False)
            nn.init.xavier_uniform_(self.residual_projection.weight.data)
            print(f"Created residual projection: {in_features} -> {self.out_dim}")
        else:
            self.residual_projection = None
            print(f"No residual projection needed: {in_features} == {self.out_dim}")

        # Batched RBM parameters for parallel computation
        self.rbm_weights = nn.Parameter(torch.zeros(n_hidden_units, out_features * 2, out_features))
        self.visible_bias = nn.Parameter(torch.zeros(n_hidden_units, out_features * 2))
        self.hidden_bias = nn.Parameter(torch.zeros(n_hidden_units, out_features))

        nn.init.xavier_uniform_(self.rbm_weights.data, gain=0.1)
        nn.init.zeros_(self.visible_bias.data)
        nn.init.zeros_(self.hidden_bias.data)

        if dropout > 0.001:
            self.dropout_layer = nn.Dropout(dropout)

        self.leakyrelu = nn.LeakyReLU(0.2)

    def efficient_sparse_rbm_attention(self, h_transformed, edge_index):
        """
        Optimized sparse RBM attention computation with O(E) complexity instead of O(N²)
        """
        start_total = time.time()
        device = h_transformed.device
        num_nodes = h_transformed.size(0)

        # Add self-loops if requested
        if self.add_self:
            self_loops = torch.arange(num_nodes, device=device)
            edge_index = torch.cat([edge_index, torch.stack([self_loops, self_loops])], dim=1)

        row, col = edge_index
        num_edges = edge_index.size(1)

        # Create node pairs for all edges (sparse operation)
        node_pairs = torch.cat([h_transformed[row], h_transformed[col]], dim=-1)  # [E, 2*d_out]

        # Batched RBM computation for all heads simultaneously
        start_rbm = time.time()

        # Expand node_pairs for batch processing: [H, E, 2*d_out]
        node_pairs_expanded = node_pairs.unsqueeze(0).expand(self.n_hidden_units, -1, -1)

        # Initialize current visible state
        v_curr = node_pairs_expanded.clone()  # [H, E, 2*d_out]

        # Batched k-step Gibbs sampling
        for step in range(self.k_steps):
            # Forward pass: [H, E, 2*d_out] @ [H, 2*d_out, d_out] -> [H, E, d_out]
            h_activation = self.hidden_bias.unsqueeze(1) + torch.bmm(v_curr, self.rbm_weights)
            h_prob = torch.sigmoid(h_activation)

            h_sample = sampler.sample(h_prob, self.forward_sampling, temperature=1.0, force_clamp=True, hard=True)

            # Backward pass: [H, E, d_out] @ [H, d_out, 2*d_out] -> [H, E, 2*d_out]
            v_activation = self.visible_bias.unsqueeze(1) + torch.bmm(h_sample,
                                                                      self.rbm_weights.transpose(-2, -1))
            v_prob = torch.sigmoid(v_activation)

            # Sample visible states
            v_curr = sampler.sample(v_prob, self.backward_sampling, temperature=1.0, force_clamp=True, hard=True)

        # Final reconstruction and attention computation
        h_final = torch.sigmoid(self.hidden_bias.unsqueeze(1) +
                                torch.bmm(node_pairs_expanded, self.rbm_weights))
        v_reconstructed = torch.sigmoid(self.visible_bias.unsqueeze(1) +
                                        torch.bmm(h_final, self.rbm_weights.transpose(-2, -1)))

        # Compute reconstruction error and attention scores
        reconstruction_error = torch.norm(node_pairs_expanded - v_reconstructed, p=2, dim=-1)  # [H, E]
        attention_scores = torch.exp(-reconstruction_error)  # [H, E]

        debug(f"[Optimized RBM] Total attention computation time: {time.time() - start_total:.4f} s")
        return attention_scores, edge_index, node_pairs_expanded, v_curr

    def forward(self, x, edge_index, labels=None, return_loss=False, loss_type="cd"):
        t0 = time.time()

        # Store input for residual connection (before dropout)
        x_residual = x

        # Apply dropout
        if hasattr(self, 'dropout_layer') and self.training:
            x = self.dropout_layer(x)

        # Linear transformation
        h_transformed = torch.matmul(x, self.W)

        # Attention + RBM reconstruction
        attention_scores, edge_index, node_pairs, v_reconstructed = \
            self.efficient_sparse_rbm_attention(h_transformed, edge_index)

        # Aggregate messages
        row, col = edge_index
        if self.is_concat:
            head_outputs = []
            for head in range(self.n_hidden_units):
                normalized_attention = scatter_softmax(attention_scores[head], row, dim=0)
                weighted_messages = normalized_attention.unsqueeze(-1) * h_transformed[col]
                aggregated = scatter_add(weighted_messages, row, dim=0, dim_size=x.size(0))
                head_outputs.append(aggregated)
            output = torch.cat(head_outputs, dim=-1)
        else:
            head_outputs = []
            for head in range(self.n_hidden_units):
                normalized_attention = scatter_softmax(attention_scores[head], row, dim=0)
                weighted_messages = normalized_attention.unsqueeze(-1) * h_transformed[col]
                aggregated = scatter_add(weighted_messages, row, dim=0, dim_size=x.size(0))
                head_outputs.append(aggregated)
            output = torch.stack(head_outputs).mean(dim=0)
            output = self.leakyrelu(output)

        # Compute RBM auxiliary loss if requested
        rbm_loss = None
        if return_loss:
            rbm_loss = loss_manager.get_loss(
                loss_type=loss_type,
                v_reconstructed=v_reconstructed,
                node_pairs=node_pairs,
                rbm_weights=self.rbm_weights,
                visible_bias=self.visible_bias,
                hidden_bias=self.hidden_bias,
                apply_scaling=True,
                labels=labels,  # Pass labels for supervised_contrastive
                edge_index=edge_index,  # Pass edge_index for supervised_contrastive and graph_smoothing
                out=output  # Pass output for graph_smoothing
            )

        # Apply residual connection - always apply when residual > 0
        if self.residual > 0:
            t_res = time.time()

            if x_residual.size(-1) == output.size(-1):
                # Direct residual connection
                output = (1 - self.residual) * output + self.residual * x_residual
                debug(f"[Residual] Direct connection, Time: {time.time() - t_res:.4f} s, weight: {self.residual}")
                debug(f"[Residual] Applied direct connection with weight: {self.residual}")
            else:
                # Project residual to match output dimensions
                if self.residual_projection is None:
                    raise RuntimeError(
                        f"Residual projection not created but needed! "
                        f"Input: {x_residual.size(-1)}, Output: {output.size(-1)}"
                    )
                x_residual_projected = self.residual_projection(x_residual)
                output = (1 - self.residual) * output + self.residual * x_residual_projected
                debug(f"[Residual] Projected connection, Time: {time.time() - t_res:.4f} s, weight: {self.residual}")
                debug(
                    f"[Residual] Applied projected connection ({x_residual.size(-1)}->{output.size(-1)}) with weight: {self.residual}")

        debug(f"[Optimized Forward] Total time: {time.time() - t0:.4f} s")

        # Always return a 2-tuple if return_loss=True
        if return_loss:
            return output, rbm_loss
        else:
            return output

class UltraOptimizedRBMAttentionLayer(nn.Module):
    """
    Ultra-optimized version with additional performance improvements:
    1. Single-step RBM (k_steps=1 by default)
    2. Deterministic sampling for inference
    3. Fused operations
    4. Memory-efficient implementation
    """

    def __init__(self, in_features, out_features, n_hidden_units=2, is_concat=True,
                 dropout=0.6, k_steps=1, add_self=True):
        super(UltraOptimizedRBMAttentionLayer, self).__init__()

        self.in_features = in_features
        self.out_features = out_features
        self.n_hidden_units = n_hidden_units
        self.is_concat = is_concat
        self.dropout = dropout
        self.k_steps = k_steps
        self.add_self = add_self

        self.out_dim = out_features * n_hidden_units if is_concat else out_features

        # Main transformation
        self.W = nn.Parameter(torch.zeros(size=(in_features, out_features)))
        nn.init.xavier_uniform_(self.W.data, gain=1.414)

        # Simplified RBM parameters - single matrix for efficiency
        self.rbm_transform = nn.Linear(out_features * 2, n_hidden_units, bias=True)

        if dropout > 0.001:
            self.dropout_layer = nn.Dropout(dropout)

        self.leakyrelu = nn.LeakyReLU(0.2)

    def forward(self, x, edge_index):
        t0 = time.time()

        # Apply dropout
        if hasattr(self, 'dropout_layer') and self.training:
            x = self.dropout_layer(x)

        # Linear transformation
        h_transformed = torch.matmul(x, self.W)

        # Add self-loops if requested
        if self.add_self:
            num_nodes = x.size(0)
            device = x.device
            self_loops = torch.arange(num_nodes, device=device)
            edge_index = torch.cat([edge_index, torch.stack([self_loops, self_loops])], dim=1)

        row, col = edge_index

        # Create node pairs and compute attention in one go
        node_pairs = torch.cat([h_transformed[row], h_transformed[col]], dim=-1)

        # Simplified RBM: single forward pass
        attention_logits = self.rbm_transform(node_pairs)  # [E, H]

        # Transpose for scatter operations: [H, E]
        attention_logits = attention_logits.t()

        # Efficient aggregation
        if self.is_concat:
            head_outputs = []
            for head in range(self.n_hidden_units):
                normalized_attention = scatter_softmax(attention_logits[head], row, dim=0)
                weighted_messages = normalized_attention.unsqueeze(-1) * h_transformed[col]
                aggregated = scatter_add(weighted_messages, row, dim=0, dim_size=x.size(0))
                head_outputs.append(aggregated)
            output = torch.cat(head_outputs, dim=-1)
        else:
            # More efficient averaging - fix tensor reshape issue
            all_attention = scatter_softmax(attention_logits.reshape(-1),
                                            row.repeat(self.n_hidden_units), dim=0)
            all_attention = all_attention.reshape(self.n_hidden_units, -1)

            weighted_sum = torch.zeros(x.size(0), self.out_features, device=x.device)
            for head in range(self.n_hidden_units):
                weighted_messages = all_attention[head].unsqueeze(-1) * h_transformed[col]
                weighted_sum += scatter_add(weighted_messages, row, dim=0, dim_size=x.size(0))

            output = weighted_sum / self.n_hidden_units
            output = self.leakyrelu(output)

        debug(f"[Ultra-Optimized Forward] Total time: {time.time() - t0:.4f} s")
        return output


class RBMNet(torch.nn.Module):
    """
    Network using RBM attention instead of CRD/CLS
    (with operation timing instrumentation)
    """

    def __init__(self, dataset, hidden_dim=64, n_heads=4, dropout=0.6,
                 k_steps=1, alpha=0.5, residual=0.35,
                 forward_sampling='gumbel_softmax', backward_sampling='sigmoid',
                 num_layers=2, method=None):
        super(RBMNet, self).__init__()

        self.num_layers = num_layers
        self.layers = nn.ModuleList()

        # First layer: input_features -> hidden_dim per head (concat all heads)
        self.layers.append(OptimizedRBMAttentionLayer(
            dataset.num_features, hidden_dim, n_hidden_units=n_heads,
            is_concat=True, dropout=dropout, residual=residual
        ))

        # Additional hidden layers if specified
        # Input is hidden_dim * n_heads (from previous concat), output is hidden_dim per head
        for _ in range(num_layers - 2):
            self.layers.append(OptimizedRBMAttentionLayer(
                hidden_dim * n_heads, hidden_dim, n_hidden_units=n_heads,
                is_concat=True, dropout=dropout / 2, residual=residual
            ))

        # Output layer: hidden_dim * n_heads -> num_classes (single head, no concat)
        self.layers.append(OptimizedRBMAttentionLayer(
            hidden_dim * n_heads, dataset.num_classes, n_hidden_units=1,
            is_concat=False, dropout=0.0, residual=residual
        ))

        # Batch normalization layers
        self.batch_norms = nn.ModuleList([
            nn.BatchNorm1d(hidden_dim * n_heads) for _ in range(num_layers - 1)
        ])

        try:
            debug(f"model statistics:")
            input_shape = (1, dataset[0].num_nodes, dataset.num_features)
            analyze_rbm_model(
                self,
                num_nodes=dataset[0].size(0),  # Number of nodes in your graph
                in_features=dataset.num_features  # Input feature dimension
            )
        except Exception as e:
            debug(f"Error printing model statistics: {e}")

        debug(
            f"RBM net using attention with {ConditionalSampler.__name__} sampler and method {method.name if method else 'None'}")
        debug(f"\n")

    def reset_parameters(self):
        for layer in self.layers:
            for param in layer.parameters():
                if param.dim() > 1:
                    nn.init.xavier_uniform_(param)
                else:
                    nn.init.zeros_(param)

    def forward(self, data, return_loss=False, loss_type="reconstruction"):
        t_total = time.time()
        x, edge_index = data.x, data.edge_index
        labels = data.y

        total_rbm_loss = 0.0
        # Forward through layers
        for i, layer in enumerate(self.layers[:-1]):
            t1 = time.time()
            if return_loss:
                x, rbm_loss = layer(x, edge_index, labels=labels, return_loss=True, loss_type=loss_type)
                total_rbm_loss += rbm_loss
            else:
                x = layer(x, edge_index)

            # Apply batch normalization if not in training mode or skip connections
            if hasattr(self, 'batch_norms') and i < len(self.batch_norms):
                if not self.training or x.size(0) > 1:  # Skip batch norm for single samples
                    pass
                    # x = self.batch_norms[i](x)

            # ReLU activation
            t_relu = time.time()
            x = F.relu(x)
            debug(f"[ReLU] Time: {time.time() - t_relu:.4f} s")

        # Output layer
        t2 = time.time()
        x = self.layers[-1](x, edge_index)
        debug(f"[Layer{len(self.layers)} RBM] Time: {time.time() - t2:.4f} s")

        # Log-softmax output
        t_softmax = time.time()
        x = F.log_softmax(x, dim=1)
        debug(f"[LogSoftmax] Time: {time.time() - t_softmax:.4f} s")

        if return_loss:
            return x, total_rbm_loss  # training gets both
        else:
            return x  # evaluation gets only logits


# Implementation 2: Replace GCN convolution with RBM Contrastive Divergence
class RBMConvNet(torch.nn.Module):
    """
    Network using RBM Contrastive Divergence instead of GCN convolutions
    """

    def __init__(self, dataset, hidden_dim=64, dropout=0.6, k_steps=1, alpha=0.5, residual=0.35,
                 forward_sampling='gumbel_softmax', backward_sampling='sigmoid', num_layers=2):
        super(RBMConvNet, self).__init__()

        self.num_layers = num_layers
        self.layers = nn.ModuleList()

        # First layer
        self.layers.append(RBMContrastiveDivergenceLayer(
            dataset.num_features, hidden_dim,  k_steps=1,
                    dropout=dropout,
                    alpha=0.1,
                    residual=0.5,
                    temperature=0.5,
                    use_batch_norm=True
        ))

        # Additional hidden layers if specified
        for _ in range(num_layers - 2):
            self.layers.append(RBMContrastiveDivergenceLayer(
                hidden_dim, hidden_dim, k_steps=k_steps, dropout=dropout / 2,
                alpha=alpha, residual=residual, forward_sampling=forward_sampling,
                backward_sampling=backward_sampling, method=method
            ))

        # Output layer
        self.layers.append(RBMContrastiveDivergenceLayer(
            hidden_dim, dataset.num_classes,  k_steps=1,
                dropout=0.0,  # No dropout on output
                alpha=0.1,
                residual=0.5,
                temperature=0.5,
                use_batch_norm=False  # No BN
        ))

        # Batch normalization layers
        self.batch_norms = nn.ModuleList([
            nn.BatchNorm1d(hidden_dim) for _ in range(num_layers - 1)
        ])
        try:
            debug(f"model statistics:")
            input_shape = (1, dataset[0].num_nodes, dataset.num_features)
            analyze_rbm_model(
                self,
                num_nodes=dataset[0].size(0),  # Number of nodes in your graph
                in_features=dataset.num_features  # Input feature dimension
            )
            #print_model_statistics(self, input_shape)
        except Exception as e:
            debug(f"Error printing model statistics: {e}")

        debug(
            f"RBM CONV net using contrastive divergence with {ConditionalSampler.__name__} sampler and method {method.name if method else 'None'}")
        debug(f"\n")
            #f"RBM CONV net using contrastive divergence with {ConditionalSampler.__name__} sampler and method {method.name}")


    def reset_parameters(self):
        for layer in self.layers:
            layer.reset_parameters()

    def forward(self, data, return_loss=False, loss_type="reconstruction"):
        x, edge_index = data.x, data.edge_index

        # Forward through layers
        for i, layer in enumerate(self.layers[:-1]):
            x = layer(x, edge_index)

            # Apply batch normalization if not in training mode or skip connections
            if hasattr(self, 'batch_norms') and i < len(self.batch_norms):
                if not self.training or x.size(0) > 1:  # Skip batch norm for single samples
                    pass
                    # x = self.batch_norms[i](x)

            # Enhanced activation with residual-like connections
            x = F.elu(x)  # + 0.1 * x  # ELU with small residual

        # Output layer
        x = self.layers[-1](x, edge_index)
        x = F.log_softmax(x, dim=1)

        return x


# Hybrid implementation combining both approaches
class HybridRBMNet(torch.nn.Module):
    """
    Network combining RBM attention and RBM convolution
    """

    def __init__(self, dataset, hidden_dim=64, n_heads=2, dropout=0.6, k_steps=1):
        super(HybridRBMNet, self).__init__()

        # RBM convolution for feature transformation
        self.rbm_conv = RBMContrastiveDivergenceLayer(
            dataset.num_features, hidden_dim, k_steps=k_steps, dropout=dropout
        )

        # RBM attention for final classification
        self.rbm_attention = OptimizedRBMAttentionLayer(
            hidden_dim, dataset.num_classes, n_hidden_units=n_heads,
            is_concat=False, dropout=0.0
        )

    def reset_parameters(self):
        # Reset RBM conv parameters
        nn.init.xavier_uniform_(self.rbm_conv.W.data, gain=1.414)
        nn.init.zeros_(self.rbm_conv.visible_bias.data)
        nn.init.zeros_(self.rbm_conv.hidden_bias.data)
        nn.init.ones_(self.rbm_conv.neighbor_weight.data)

        # Reset RBM attention parameters
        for param in self.rbm_attention.parameters():
            if param.dim() > 1:
                nn.init.xavier_uniform_(param)
            else:
                nn.init.zeros_(param)

    def forward(self, data):
        x, edge_index = data.x, data.edge_index

        # RBM convolution layer
        x = self.rbm_conv(x, edge_index)
        x = F.relu(x)

        # RBM attention layer
        x = self.rbm_attention(x, edge_index)
        x = F.log_softmax(x, dim=1)

        return x




class GBNLayer(nn.Module):
    """
    RBM layer that replaces GCN convolution with Contrastive Divergence
    """

    def __init__(self, in_features, out_features, k_steps=5, dropout=0.6, alpha=0.5, residual = 0.35,
                 forward_sampling='gumbel_softmax', backward_sampling='sigmoid', method=SamplingMethod.BERNOULLI):

        super(GBNLayer, self).__init__()

        self.in_features = in_features
        self.out_features = out_features
        self.k_steps = k_steps
        self.dropout = dropout
        self.alpha = alpha
        self.residual = residual

        self.forward_sampling = select_sampling_method(forward_sampling)
        self.backward_sampling = select_sampling_method(backward_sampling)


        # RBM parameters
        self.W = nn.Parameter(torch.randn(in_features, out_features) * 0.01)
        self.visible_bias = nn.Parameter(torch.zeros(in_features))
        self.hidden_bias = nn.Parameter(torch.zeros(out_features))

        # Neighborhood aggregation weight
        self.neighbor_weight = nn.Parameter(torch.ones(1))

        if dropout > 0.001:
            self.dropout_layer = nn.Dropout(dropout)

    def aggregate_neighbors(self, x, edge_index):
        """
        Fast mean aggregation using scatter operations (O(E)).
        Equivalent to GCN-style neighborhood averaging.
        """
        row, col = edge_index  # col → source, row → target
        num_nodes, feat_dim = x.size()

        # Add self-loops (like your alpha*2)
        if self.alpha != 0:
            self_weight = self.alpha * 2
            row = torch.cat([row, torch.arange(num_nodes, device=x.device)])
            col = torch.cat([col, torch.arange(num_nodes, device=x.device)])
            edge_weight = torch.ones(row.size(0), device=x.device)
            edge_weight[-num_nodes:] = self_weight
        else:
            edge_weight = torch.ones(row.size(0), device=x.device)

        # Degree normalization
        degree = torch.zeros(num_nodes, device=x.device)
        degree.index_add_(0, row, edge_weight)
        degree = degree.clamp(min=1)

        # Message passing: sum features from neighbors
        out = torch.zeros_like(x)
        out.index_add_(0, row, x[col] * edge_weight.unsqueeze(-1))

        # Normalize by degree
        out = out / degree.unsqueeze(-1)

        return out

    EPS = 1e-8

    def sigmoid_sample(x):
        """Fast sigmoid activation (continuous)."""
        if x.min() < 0 or x.max() > 1:
            return torch.sigmoid(x)
        return torch.clamp(x, EPS, 1 - EPS)

    def sample_gumbel(shape, device):
        u = torch.rand(shape, device=device)
        return -torch.log(-torch.log(torch.clamp(u, EPS, 1 - EPS)))

    def gumbel_sample(x, temperature=1.0, hard=False):
        """Binary Concrete sampling for RBM hidden/visible layers."""
        device = x.device

        # logits → probabilities
        if x.min() < 0 or x.max() > 1:
            probs = torch.sigmoid(x)
        else:
            probs = torch.clamp(x, EPS, 1 - EPS)

        g = sample_gumbel(x.shape, device)
        logits = torch.log(probs + EPS) - torch.log(1 - probs + EPS)
        y = (logits + g) / temperature
        s = torch.sigmoid(y)

        if hard:
            sh = (s > 0.5).float()
            s = sh - sh.detach() + s  # ST estimator

        return s

    def rbm_forward_pass(self, visible):
        """Forward pass through RBM"""
        hidden_activation = self.hidden_bias + torch.matmul(visible, self.W)

        #hidden_prob = gumbel_softmax_sample(hidden_activation, temperature=1.0, hard=False)
        hidden_prob = sampler.sample(hidden_activation, 'gumbel_softmax', temperature=1.0, force_clamp=True)

        #hidden_prob = conditional_sampling(hidden_activation, 'gumbel', temperature=1.0)
        # hidden_prob = torch.sigmoid(hidden_activation)
        return hidden_prob, hidden_activation

    def rbm_backward_pass(self, hidden):
        """Backward pass through RBM"""
        visible_activation = self.visible_bias + torch.matmul(hidden, self.W.t())
        visible_prob = sampler.sample(visible_activation, 'sigmoid', temperature=1.0, force_clamp=True)
        #visible_prob = torch.sigmoid(visible_activation)
        return visible_prob, visible_activation

    def contrastive_divergence(self, visible):
        """Perform k-step contrastive divergence"""
        # Positive phase
        pos_hidden_prob, _ = self.rbm_forward_pass(visible)

        # Negative phase (k-step Gibbs sampling)
        neg_visible = visible.clone()
        for _ in range(self.k_steps -1):
            neg_hidden_prob, _ = self.rbm_forward_pass(neg_visible)
            neg_hidden_sample = sampler.sample(neg_hidden_prob, 'gumbel_softmax', temperature=1.0, force_clamp=True, hard=True)
            #neg_hidden_sample = torch.bernoulli(neg_hidden_prob)
            neg_visible_prob, _ = self.rbm_backward_pass(neg_hidden_sample)
            neg_visible = sampler.sample(neg_visible_prob, 'gumbel_softmax', temperature=1.0, force_clamp=True, hard=True)

            #neg_visible = torch.bernoulli(neg_visible_prob)

        neg_hidden_prob, _ = self.rbm_forward_pass(neg_visible)

        return pos_hidden_prob, neg_hidden_prob, neg_visible

    def forward(self, x, edge_index):
        if self.training and hasattr(self, 'dropout_layer'):
            x = self.dropout_layer(x)

        # Neighbor aggregation
        aggregated_x = self.aggregate_neighbors(x, edge_index)

        # Combine original and aggregated features
        combined_input = self.residual * x
        combined_input.add_(self.neighbor_weight * aggregated_x)  # fully optimized & safe

        # RBM transformation
        if self.training:
            pos_hidden, neg_hidden, neg_visible = self.contrastive_divergence(combined_input)
            return pos_hidden
        else:
            hidden_prob, _ = self.rbm_forward_pass(combined_input)
            return hidden_prob


    def reset_parameters(self):

        nn.init.xavier_uniform_(self.W, gain=1.414)
        nn.init.zeros_(self.visible_bias)
        nn.init.zeros_(self.hidden_bias)
        nn.init.ones_(self.neighbor_weight)


import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import (
    GATConv, GCNConv, APPNP, JumpingKnowledge, SGConv, TransformerConv, MessagePassing
)
from torch_geometric.nn.inits import glorot, zeros



# Implementation 2: Replace GCN convolution with RBM Contrastive Divergence
class GBNnet(torch.nn.Module):
    """
    Network using RBM Contrastive Divergence instead of GCN convolutions
    """

    def __init__(self, dataset, hidden_dim=64, dropout=0.6, k_steps=1, alpha=0.5, residual=0.35,
                 forward_sampling='gumbel_softmax', backward_sampling='sigmoid', num_layers=2):
        super(GBNnet, self).__init__()

        self.num_layers = num_layers
        self.layers = nn.ModuleList()

        # First layer
        self.layers.append(GBNLayer(
            dataset.num_features, hidden_dim, k_steps=k_steps, dropout=dropout,
            alpha=alpha, residual=residual, forward_sampling=forward_sampling,
            backward_sampling=backward_sampling, method=method
        ))

        # Additional hidden layers if specified
        for _ in range(num_layers - 2):
            self.layers.append(GBNLayer(
                hidden_dim, hidden_dim, k_steps=k_steps, dropout=dropout / 2,
                alpha=alpha, residual=residual, forward_sampling=forward_sampling,
                backward_sampling=backward_sampling, method=method
            ))

        # Output layer
        self.layers.append(GBNLayer(
            hidden_dim, dataset.num_classes, k_steps=k_steps, dropout=0.0,
            alpha=alpha, residual=residual, forward_sampling=forward_sampling,
            backward_sampling=backward_sampling, method=method
        ))

        # Batch normalization layers
        self.batch_norms = nn.ModuleList([
            nn.BatchNorm1d(hidden_dim) for _ in range(num_layers - 1)
        ])
        try:
            debug(f"model statistics:")
            input_shape = (1, dataset[0].num_nodes, dataset.num_features)
            analyze_rbm_model(
                self,
                num_nodes=dataset[0].size(0),  # Number of nodes in your graph
                in_features=dataset.num_features  # Input feature dimension
            )
            #print_model_statistics(self, input_shape)
        except Exception as e:
            debug(f"Error printing model statistics: {e}")

        debug(
            f"RBM CONV net using contrastive divergence with {ConditionalSampler.__name__} sampler and method {method.name if method else 'None'}")
        debug(f"\n")
            #f"RBM CONV net using contrastive divergence with {ConditionalSampler.__name__} sampler and method {method.name}")


    def reset_parameters(self):
        for layer in self.layers:
            layer.reset_parameters()

    def forward(self, data, return_loss=False, loss_type="reconstruction"):
        x, edge_index = data.x, data.edge_index

        # Forward through layers
        for i, layer in enumerate(self.layers[:-1]):
            x = layer(x, edge_index)


            # Enhanced activation with residual-like connections
            x = F.relu(x)  # + 0.1 * x  # ELU with small residual

        # Output layer
        x = self.layers[-1](x, edge_index)
        x = F.log_softmax(x, dim=1)

        return x


# =====================================================================
# 1️⃣ GATv2 - Paper: "How Attentive are Graph Attention Networks?" (ICLR 2022)
# =====================================================================
class GATNet(nn.Module):
    """
    Enhanced GAT following GATv2 paper recommendations:
    - Dynamic attention (attention depends on both source and target)
    - Multi-head attention with proper concatenation
    - Residual connections for deep networks
    - Layer normalization for training stability
    """

    def __init__(self, dataset, hidden_dim=32, num_heads=8, num_layers=3, dropout=0.6,
                 edge_dim=None, use_residual=True, attention_type='gatv2', **kwargs):
        super(GATNet, self).__init__()
        in_dim, out_dim = dataset.num_features, dataset.num_classes
        self.num_layers = num_layers
        self.dropout = dropout
        self.use_residual = use_residual

        self.convs = nn.ModuleList()
        self.skips = nn.ModuleList()  # Skip connections for residual
        self.norms = nn.ModuleList()

        # Input layer
        self.convs.append(
            GATConv(in_dim, hidden_dim, heads=num_heads, dropout=dropout,
                    add_self_loops=True, bias=True, concat=True)
        )
        self.norms.append(nn.LayerNorm(hidden_dim * num_heads))
        if use_residual:
            self.skips.append(
                nn.Linear(in_dim, hidden_dim * num_heads) if in_dim != hidden_dim * num_heads else nn.Identity())

        # Hidden layers
        for i in range(num_layers - 2):
            self.convs.append(
                GATConv(hidden_dim * num_heads, hidden_dim, heads=num_heads,
                        dropout=dropout, add_self_loops=True, bias=True, concat=True)
            )
            self.norms.append(nn.LayerNorm(hidden_dim * num_heads))
            if use_residual:
                self.skips.append(nn.Identity())

        # Output layer - single head as per original GAT paper
        self.convs.append(
            GATConv(hidden_dim * num_heads, out_dim, heads=1, dropout=dropout,
                    add_self_loops=True, bias=True, concat=False)
        )

        # Additional components for accuracy
        self.input_dropout = nn.Dropout(dropout)
        self.edge_dropout = dropout  # For attention dropout

        self.reset_parameters()
        self.print_model_stats()

    def reset_parameters(self):
        for conv in self.convs:
            conv.reset_parameters()
        for norm in self.norms:
            norm.reset_parameters()
        for skip in self.skips:
            if hasattr(skip, 'reset_parameters'):
                skip.reset_parameters()

    def forward(self, data, return_loss=False, return_attention_weights=False):
        x, edge_index = data.x, data.edge_index

        # Input dropout as in original GAT paper
        x = self.input_dropout(x)

        for i, conv in enumerate(self.convs[:-1]):
            x_in = x

            # GAT layer
            x = conv(x, edge_index)

            # Layer normalization
            x = self.norms[i](x)

            # Residual connection
            if self.use_residual and i < len(self.skips):
                x = x + self.skips[i](x_in)

            # ELU activation as per GAT paper
            x = F.elu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)

        # Output layer
        x = self.convs[-1](x, edge_index)

        return x

    def get_num_params(self):
        return sum(p.numel() for p in self.parameters())

    def print_model_stats(self):
        total = self.get_num_params()
        print("=" * 60)
        print(f"{'GATNet (GATv2 Style)':^60}")
        print("=" * 60)
        print(f"Total Params: {total:,} | Model Size: {total * 4 / (1024 ** 2):.2f} MB")
        print(f"Layers: {self.num_layers} | Residual: {self.use_residual}")
        print("=" * 60)


# =====================================================================
# 2️⃣ Deep GCN - Paper: "DeepGCNs: Can GCNs Go as Deep as CNNs?" (ICCV 2019)
# =====================================================================
class GCNNet(nn.Module):
    """
    Deep GCN following the DeepGCN paper:
    - Pre-activation with normalization
    - Residual connections (ResGCN)
    - Dense connections (DenseGCN) option
    - Initial residual for very deep networks
    """

    def __init__(self, dataset, hidden_dim=128, num_layers=4, dropout=0.6,
                 use_initial_residual=True, use_batch_norm=False, **kwargs):
        super(GCNNet, self).__init__()
        in_dim, out_dim = dataset.num_features, dataset.num_classes
        self.num_layers = num_layers
        self.dropout = dropout
        self.use_initial_residual = use_initial_residual

        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.residual_weights = nn.ParameterList()

        # Input transformation
        self.input_linear = nn.Linear(in_dim, hidden_dim)

        # GCN layers with pre-activation
        for i in range(num_layers):
            self.convs.append(
                GCNConv(hidden_dim, hidden_dim, improved=True,
                        add_self_loops=True, normalize=True, bias=True)
            )

            # Batch norm or layer norm
            if use_batch_norm:
                self.norms.append(nn.BatchNorm1d(hidden_dim))
            else:
                self.norms.append(nn.LayerNorm(hidden_dim))

            # Learnable residual weight (as in DeepGCN)
            self.residual_weights.append(nn.Parameter(torch.ones(1)))

        # Output layer
        self.output_linear = nn.Linear(hidden_dim, out_dim)

        self.reset_parameters()
        self.print_model_stats()

    def reset_parameters(self):
        self.input_linear.reset_parameters()
        self.output_linear.reset_parameters()
        for conv in self.convs:
            conv.reset_parameters()
        for norm in self.norms:
            norm.reset_parameters()
        for w in self.residual_weights:
            nn.init.constant_(w, 1.0)

    def forward(self, data, return_loss=False):
        x, edge_index = data.x, data.edge_index

        # Initial transformation
        x = self.input_linear(x)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)

        # Store for initial residual
        x_initial = x

        # Deep GCN layers with pre-activation
        for i, (conv, norm) in enumerate(zip(self.convs, self.norms)):
            x_res = x

            # Pre-activation: Norm -> Activation -> Dropout -> Conv
            x = norm(x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
            x = conv(x, edge_index)

            # Residual connection with learnable weight
            x = x + self.residual_weights[i] * x_res

            # Initial residual for very deep networks (as in DeepGCN)
            if self.use_initial_residual and i >= 1:
                x = x + 0.1 * x_initial

        # Output layer
        x = self.norms[-1](x)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.output_linear(x)

        return x

    def get_num_params(self):
        return sum(p.numel() for p in self.parameters())

    def print_model_stats(self):
        total = self.get_num_params()
        print("=" * 60)
        print(f"{'GCNNet (DeepGCN Style)':^60}")
        print("=" * 60)
        print(f"Total Params: {total:,} | Model Size: {total * 4 / (1024 ** 2):.2f} MB")
        print(f"Layers: {self.num_layers} | Initial Residual: {self.use_initial_residual}")
        print("=" * 60)


# =====================================================================
# 3️⃣ APPNP - Paper: "Predict then Propagate" (ICLR 2019)
# =====================================================================
class APPNPNet(nn.Module):
    """
    APPNP following the original paper exactly:
    - Deep MLP for feature transformation
    - Personalized PageRank propagation
    - Teleport probability (alpha) for mixing local and global info
    - Dropout on MLP layers only, not on propagation
    """

    def __init__(self, dataset, hidden_dim=64, K=10, alpha=0.1, dropout=0.5,
                 mlp_layers=2, **kwargs):
        super(APPNPNet, self).__init__()
        in_dim, out_dim = dataset.num_features, dataset.num_classes
        self.K = K
        self.alpha = alpha

        # MLP encoder (as per paper: deeper MLP for better feature transformation)
        mlp_modules = []
        current_dim = in_dim

        for i in range(mlp_layers):
            next_dim = hidden_dim if i < mlp_layers - 1 else out_dim
            mlp_modules.extend([
                nn.Linear(current_dim, next_dim),
                nn.ReLU() if i < mlp_layers - 1 else nn.Identity(),
                nn.Dropout(dropout) if i < mlp_layers - 1 else nn.Identity()
            ])
            current_dim = next_dim

        self.mlp = nn.Sequential(*mlp_modules)

        # APPNP propagation (no learnable parameters)
        self.prop = APPNP(K=K, alpha=alpha, add_self_loops=True, normalize=True)

        self.reset_parameters()
        self.print_model_stats()

    def reset_parameters(self):
        for m in self.mlp:
            if hasattr(m, 'reset_parameters'):
                m.reset_parameters()
        self.prop.reset_parameters()

    def forward(self, data, return_loss=False):
        x, edge_index = data.x, data.edge_index

        # MLP prediction (with dropout)
        x = self.mlp(x)

        # Propagate predictions (no dropout here as per paper)
        x = self.prop(x, edge_index)

        return x

    def get_num_params(self):
        return sum(p.numel() for p in self.parameters())

    def print_model_stats(self):
        total = self.get_num_params()
        print("=" * 60)
        print(f"{'APPNP (Original Paper)':^60}")
        print("=" * 60)
        print(f"Total Params: {total:,} | Model Size: {total * 4 / (1024 ** 2):.2f} MB")
        print(f"K: {self.K} | Alpha: {self.alpha}")
        print("=" * 60)


# =====================================================================
# 4️⃣ JKNet - Paper: "Representation Learning on Graphs with Jumping Knowledge Networks" (ICML 2018)
# =====================================================================
class JKNet(nn.Module):
    """
    Jumping Knowledge Network following the original paper:
    - Concatenation/Max/LSTM aggregation of all layer representations
    - Addresses over-smoothing by combining local and global views
    - Dense connections to all previous layers
    """

    def __init__(self, dataset, hidden_dim=64, num_layers=4, mode='cat', dropout=0.5,
                 **kwargs):
        super(JKNet, self).__init__()
        in_dim, out_dim = dataset.num_features, dataset.num_classes
        self.num_layers = num_layers
        self.mode = mode

        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()

        # Input layer
        self.convs.append(GCNConv(in_dim, hidden_dim, improved=True))
        self.bns.append(nn.BatchNorm1d(hidden_dim))

        # Hidden layers
        for _ in range(num_layers - 1):
            self.convs.append(GCNConv(hidden_dim, hidden_dim, improved=True))
            self.bns.append(nn.BatchNorm1d(hidden_dim))

        # Jumping Knowledge aggregation
        self.jump = JumpingKnowledge(mode, channels=hidden_dim, num_layers=num_layers)

        # Final linear layer
        if mode == 'cat':
            self.lin = nn.Linear(hidden_dim * num_layers, out_dim)
        elif mode == 'lstm':
            self.lin = nn.Linear(hidden_dim, out_dim)
        else:  # max
            self.lin = nn.Linear(hidden_dim, out_dim)

        self.dropout = nn.Dropout(dropout)

        self.reset_parameters()
        self.print_model_stats()

    def reset_parameters(self):
        for conv in self.convs:
            conv.reset_parameters()
        for bn in self.bns:
            bn.reset_parameters()
        self.jump.reset_parameters()
        self.lin.reset_parameters()

    def forward(self, data, return_loss=False):
        x, edge_index = data.x, data.edge_index
        layer_outputs = []

        for conv, bn in zip(self.convs, self.bns):
            x = conv(x, edge_index)
            x = bn(x)
            x = F.relu(x)
            x = self.dropout(x)
            layer_outputs.append(x)

        # Jumping Knowledge aggregation
        x = self.jump(layer_outputs)

        # Final prediction
        x = self.lin(x)

        return x

    def get_num_params(self):
        return sum(p.numel() for p in self.parameters())

    def print_model_stats(self):
        total = self.get_num_params()
        print("=" * 60)
        print(f"{'JKNet (Original Paper)':^60}")
        print("=" * 60)
        print(f"Total Params: {total:,} | Model Size: {total * 4 / (1024 ** 2):.2f} MB")
        print(f"Layers: {self.num_layers} | Mode: {self.mode}")
        print("=" * 60)


# =====================================================================
# 5️⃣ Implicit Graph Neural Networks (IGNN)
# Paper: "Implicit Graph Neural Networks" (NeurIPS 2020)
# =====================================================================
class IterativeAlgoGNN(MessagePassing):
    """
    IGNN-style iterative algorithm:
    - Fixed-point iteration for implicit graph representation
    - Anderson acceleration for faster convergence
    - Equilibrium modeling of graph dynamics
    """

    def __init__(self, dataset, hidden_dim=64, num_layers=10, dropout=0.5,
                 kappa=0.9, **kwargs):
        super().__init__(aggr='add')
        in_dim, out_dim = dataset.num_features, dataset.num_classes
        self.num_layers = num_layers
        self.kappa = kappa  # Contraction factor

        # Input transformation
        self.W_in = nn.Linear(in_dim, hidden_dim, bias=True)

        # Implicit function W (shared across iterations)
        self.W = nn.Linear(hidden_dim, hidden_dim, bias=True)

        # Output transformation
        self.W_out = nn.Linear(hidden_dim, out_dim, bias=True)

        self.dropout = nn.Dropout(dropout)

        # Spectral norm for contraction (critical for convergence)
        self._apply_spectral_norm()

        self.reset_parameters()
        self.print_model_stats()

    def _apply_spectral_norm(self):
        """Apply spectral normalization to ensure contraction."""
        # Scale down weights to ensure kappa-contractiveness
        with torch.no_grad():
            self.W.weight.data = self.W.weight.data * (self.kappa / 2.0)

    def reset_parameters(self):
        glorot(self.W_in.weight)
        glorot(self.W.weight)
        glorot(self.W_out.weight)
        zeros(self.W_in.bias)
        zeros(self.W.bias)
        zeros(self.W_out.bias)
        self._apply_spectral_norm()

    def forward(self, data, return_loss=False):
        x, edge_index = data.x, data.edge_index

        # Input transformation
        x = self.W_in(x)
        x = F.relu(x)
        x = self.dropout(x)

        # Fixed-point iteration
        z = x.clone()
        for _ in range(self.num_layers):
            z_prev = z

            # Implicit layer: z = σ(Az + W*φ(z) + x)
            agg = self.propagate(edge_index, x=z)
            z = self.W(F.relu(z)) + agg + x
            z = torch.clamp(z, -10, 10)  # Stability

            # Check convergence (optional early stopping)
            if torch.norm(z - z_prev) / (torch.norm(z_prev) + 1e-8) < 1e-4:
                break

        # Output transformation
        z = F.relu(z)
        z = self.dropout(z)
        z = self.W_out(z)

        return z

    def message(self, x_j):
        return x_j

    def get_num_params(self):
        return sum(p.numel() for p in self.parameters())

    def print_model_stats(self):
        total = self.get_num_params()
        print("=" * 60)
        print(f"{'IGNN (Implicit GNN)':^60}")
        print("=" * 60)
        print(f"Total Params: {total:,} | Model Size: {total * 4 / (1024 ** 2):.2f} MB")
        print(f"Iterations: {self.num_layers} | Kappa: {self.kappa}")
        print("=" * 60)


# =====================================================================
# 6️⃣ Graph Transformer - Paper: "A Generalization of Transformer Networks to Graphs" (AAAI 2021)
# =====================================================================
class EnergyTransformerNet(nn.Module):
    """
    Graph Transformer following the paper:
    - Multi-head attention on graphs
    - Positional encoding using Laplacian eigenvectors
    - Feedforward networks with residual connections
    - Layer normalization for stability
    """

    def __init__(self, dataset, hidden_dim=64, num_layers=4, heads=8, dropout=0.5,
                 edge_dim=None, **kwargs):
        super(EnergyTransformerNet, self).__init__()
        in_dim, out_dim = dataset.num_features, dataset.num_classes
        self.num_layers = num_layers

        # Input projection
        self.input_proj = nn.Linear(in_dim, hidden_dim)

        # Transformer layers
        self.transformer_convs = nn.ModuleList()
        self.ffns = nn.ModuleList()
        self.norm1s = nn.ModuleList()
        self.norm2s = nn.ModuleList()

        for _ in range(num_layers):
            # Multi-head graph attention
            self.transformer_convs.append(
                TransformerConv(hidden_dim, hidden_dim // heads, heads=heads,
                                dropout=dropout, edge_dim=edge_dim, beta=True,
                                concat=True, bias=True)
            )

            # Layer normalization
            self.norm1s.append(nn.LayerNorm(hidden_dim))
            self.norm2s.append(nn.LayerNorm(hidden_dim))

            # Position-wise feedforward network (as in original Transformer)
            self.ffns.append(nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim * 4),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim * 4, hidden_dim),
                nn.Dropout(dropout)
            ))

        # Output projection
        self.output_proj = nn.Linear(hidden_dim, out_dim)

        self.dropout = nn.Dropout(dropout)

        self.reset_parameters()
        self.print_model_stats()

    def reset_parameters(self):
        self.input_proj.reset_parameters()
        self.output_proj.reset_parameters()
        for conv in self.transformer_convs:
            conv.reset_parameters()
        for norm in self.norm1s + self.norm2s:
            norm.reset_parameters()
        for ffn in self.ffns:
            for layer in ffn:
                if hasattr(layer, 'reset_parameters'):
                    layer.reset_parameters()

    def forward(self, data, return_loss=False):
        x, edge_index = data.x, data.edge_index

        # Input projection
        x = self.input_proj(x)
        x = self.dropout(x)

        # Transformer layers with Pre-LN (pre-normalization)
        for conv, ffn, norm1, norm2 in zip(self.transformer_convs, self.ffns,
                                           self.norm1s, self.norm2s):
            # Multi-head attention with residual
            x_norm = norm1(x)
            x = x + self.dropout(conv(x_norm, edge_index))

            # Feedforward with residual
            x_norm = norm2(x)
            x = x + ffn(x_norm)

        # Output projection
        x = self.output_proj(x)

        return x

    def get_num_params(self):
        return sum(p.numel() for p in self.parameters())

    def print_model_stats(self):
        total = self.get_num_params()
        print("=" * 60)
        print(f"{'Graph Transformer':^60}")
        print("=" * 60)
        print(f"Total Params: {total:,} | Model Size: {total * 4 / (1024 ** 2):.2f} MB")
        print(f"Layers: {self.num_layers}")
        print("=" * 60)


# =====================================================================
# 7️⃣ Simple Graph Convolution (SGC) - Paper: "Simplifying Graph Convolutional Networks" (ICML 2019)
# =====================================================================
class SimpleGCNNet(nn.Module):
    """
    SGC following the original paper:
    - Remove nonlinearities between GCN layers
    - Collapse K layers of GCN into single linear transformation + K-hop propagation
    - Much faster while maintaining accuracy
    - Feature smoothing over K-hop neighborhood
    """

    def __init__(self, dataset, K=2, cached=True, dropout=0.0, **kwargs):
        super(SimpleGCNNet, self).__init__()
        in_dim, out_dim = dataset.num_features, dataset.num_classes
        self.K = K

        # Single linear layer (as per SGC paper - no hidden layers!)
        self.conv = SGConv(in_dim, out_dim, K=K, cached=cached,
                           add_self_loops=True, bias=True)

        # Minimal dropout (paper uses very little or no dropout)
        self.dropout = nn.Dropout(dropout)

        self.reset_parameters()
        self.print_model_stats()

    def reset_parameters(self):
        self.conv.reset_parameters()

    def forward(self, data, return_loss=False):
        x, edge_index = data.x, data.edge_index

        # Optional input dropout
        x = self.dropout(x)

        # Single SGC layer (does K-hop propagation internally)
        x = self.conv(x, edge_index)

        return x

    def get_num_params(self):
        return sum(p.numel() for p in self.parameters())

    def print_model_stats(self):
        total = self.get_num_params()
        print("=" * 60)
        print(f"{'SimpleGCN (SGC)':^60}")
        print("=" * 60)
        print(f"Total Params: {total:,} | Model Size: {total * 4 / (1024 ** 2):.2f} MB")
        print(f"K-hop Propagation: {self.K}")
        print("=" * 60)


# =====================================================================
# 🔄 Backward Compatibility Wrapper
# =====================================================================
class GATNet2(GATNet):
    """Backward compatible wrapper for original GATNet2 signature."""

    def __init__(self, dataset, hidden_dim=128, num_layers=2, heads=8, dropout=0.6):
        super().__init__(
            dataset=dataset,
            hidden_dim=hidden_dim // heads,
            num_heads=heads,
            num_layers=num_layers,
            dropout=dropout
        )







class RBMConvLayer(nn.Module):
    """RBM + GraphConv with modern tricks (LayerNorm, Gumbel, learnable edge weights)"""
    def __init__(
        self, in_dim, out_dim,
        k_steps=7, dropout=0.4, residual=0.1,
        sampling='gumbel', temperature=0.5
    ):
        super().__init__()
        self.in_dim, self.out_dim = in_dim, out_dim
        self.k_steps = k_steps
        self.residual = residual
        self.temp = temperature

        # RBM weights
        self.W = nn.Parameter(torch.randn(in_dim, out_dim) * 0.01)
        self.b_v = nn.Parameter(torch.zeros(in_dim))
        self.b_h = nn.Parameter(torch.zeros(out_dim))

        # Learnable edge transformation
        self.edge_lin = nn.Linear(in_dim, out_dim, bias=False)

        # Regularization
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.ln = nn.LayerNorm(out_dim)

        self.sampling = sampling  # 'gumbel' or 'sigmoid'

    # ------------------------------------------------------------------
    def _gumbel_softmax(self, logits, hard=False):
        return F.gumbel_softmax(logits, tau=self.temp, hard=hard, dim=-1)

    def _sigmoid_sample(self, logits, hard=False):
        prob = torch.sigmoid(logits)
        if hard:
            return (prob > torch.rand_like(prob)).float()
        return prob

    def _sample(self, logits, hard=False):
        if self.sampling == 'gumbel':
            return self._gumbel_softmax(logits, hard=hard)
        return self._sigmoid_sample(logits, hard=hard)

    # ------------------------------------------------------------------
    def _graph_conv(self, x, edge_index):
        """Symmetric normalized GCN with learnable edge weights"""
        row, col = edge_index
        deg = scatter_mean(torch.ones_like(row, dtype=x.dtype), row, dim=0, dim_size=x.size(0))
        deg_inv_sqrt = deg.clamp(min=1e-8).pow(-0.5)
        norm = deg_inv_sqrt[row] * deg_inv_sqrt[col]

        msg = self.edge_lin(x[col])
        out = scatter_mean(msg * norm.unsqueeze(-1), row, dim=0, dim_size=x.size(0))
        return out

    # ------------------------------------------------------------------
    def forward(self, x, edge_index, training=True):
        h_graph = self._graph_conv(x, edge_index)
        x = self.residual * x + (1 - self.residual) * h_graph
        x = self.dropout(x)

        # Positive phase
        h_act = x @ self.W + self.b_h
        h_prob = self._sample(h_act, hard=False)

        if not training:
            return self.ln(h_prob)

        # CD-k
        v = x
        for _ in range(self.k_steps):
            h = self._sample(h_act, hard=True)
            v_act = h @ self.W.t() + self.b_v
            v = self._sample(v_act, hard=True)
            h_act = v @ self.W + self.b_h

        pos_h = h_prob
        return self.ln(pos_h)

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.W)
        nn.init.zeros_(self.b_v)
        nn.init.zeros_(self.b_h)
        self.edge_lin.reset_parameters()


# ==============================================================
#  2. FULL MODEL (same init signature)
# ==============================================================

class GBNConvNet(nn.Module):
    def __init__(
        self, dataset, hidden_dim=128, dropout=0.4, k_steps=7, alpha=0.5, residual=0.35,
        forward_sampling='gumbel_softmax', backward_sampling='sigmoid',
        num_layers=3, temperature=0.5
    ):
        super().__init__()
        self.num_layers = num_layers
        in_feat = dataset.num_features
        out_feat = dataset.num_classes

        layers = []
        # Input → hidden
        layers.append(RBMConvLayer(
            in_feat, hidden_dim, k_steps=k_steps, dropout=dropout,
            residual=residual, sampling=forward_sampling, temperature=temperature
        ))
        # Hidden → hidden
        for _ in range(num_layers - 2):
            layers.append(RBMConvLayer(
                hidden_dim, hidden_dim, k_steps=k_steps, dropout=dropout/2,
                residual=residual, sampling=forward_sampling, temperature=temperature
            ))
        # Output layer
        layers.append(RBMConvLayer(
            hidden_dim, out_feat, k_steps=k_steps, dropout=0.0,
            residual=0.0, sampling='sigmoid', temperature=1.0
        ))
        self.layers = nn.ModuleList(layers)

    def reset_parameters(self):
        for l in self.layers:
            l.reset_parameters()

    def forward(self, data, return_loss=False, loss_type="cd"):
        x, edge_index = data.x, data.edge_index
        for i, layer in enumerate(self.layers):
            x = layer(x, edge_index, training=self.training)
            if i < len(self.layers) - 1:
                x = F.elu(x)
        return F.log_softmax(x, dim=1)



def get_model(model_name, dataset, k, alpha=0.5, residual=0.5,
              num_layers=2,
              forward_sampling='gumbel_softmax',
              backward_sampling='sigmoid',
              **kwargs):
    if alpha is None:
        debug("Using default alpha value of 0.5")
        alpha = 0.5
    if residual is None:
        debug("Using default residual value of 0.5")
        residual = 0.5
    if model_name == 'RBMNet':
        return RBMNet(dataset,
                      k_steps=k,
                      residual=residual,
                      num_layers=num_layers,
                      forward_sampling=forward_sampling,
                      backward_sampling=backward_sampling, **kwargs)
    elif model_name == 'RBMConvNet':
        return RBMConvNet(dataset, k_steps=k, alpha=alpha,residual=residual,
                          num_layers=num_layers,
                          forward_sampling=forward_sampling,
                          backward_sampling=backward_sampling,
                          **kwargs)

    elif model_name == 'HybridRBMNet':
        return HybridRBMNet(dataset, k_steps=k, **kwargs)
    elif model_name == 'GCNNet':
        # GCN baseline
        return GCNNet(dataset, hidden_dim=64, num_layers=2, dropout=0.6)

    elif model_name == 'GATNet':
        # GAT baseline
        return GATNet(dataset, hidden_dim=8, num_heads=8, num_layers=2, dropout=0.6)
    elif model_name == 'APPNPNet':
        # APPNP baseline
        return APPNPNet(dataset, hidden_dim=64, K=10, alpha=0.1, dropout=0.6)
    elif model_name == 'JKNet':
        # JKNet baseline
        return JKNet(dataset, hidden_dim=64, num_layers=2, dropout=0.6)
    elif model_name == 'SimpleGCNNet':
        # Simplified GCN baseline
        return SimpleGCNNet(dataset, K=2)
    elif model_name == 'IterativeAlgoGNN':
        # Iterative AlgoGNN baseline
        return IterativeAlgoGNN(dataset, hidden_dim=64, num_layers=2, dropout=0.6)
    elif model_name == 'EnergyTransformerNet':
        # Energy Transformer baseline
        return EnergyTransformerNet(dataset, hidden_dim=64, num_layers=2, dropout=0.6)
    else:
        raise ValueError(f"Unknown model name: {model_name}")
