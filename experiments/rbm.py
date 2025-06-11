import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from torch_geometric.utils import to_dense_adj
from tqdm import tqdm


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


class RBMContrastiveDivergenceLayer(nn.Module):
    """
    RBM layer that replaces GCN convolution with Contrastive Divergence
    """

    def __init__(self, in_features, out_features, k_steps=5, dropout=0.6, alpha=1.0, residual = 0.5,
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

        print(f"CD layer with {k_steps} folds using {forward_sampling} forward sampling and {backward_sampling} backward sampling")

    def aggregate_neighbors(self, x, edge_index):
        """Aggregate neighbor features using simple mean aggregation"""
        row, col = edge_index

        # Create adjacency matrix for aggregation
        num_nodes = x.size(0)
        adj = torch.zeros(num_nodes, num_nodes, device=x.device)
        adj[row, col] = 1.0

        # Add self-connections
        adj += torch.eye(num_nodes, device=x.device) * self.alpha * 2

        # Normalize by degree
        degree = adj.sum(dim=1, keepdim=True)
        degree[degree == 0] = 1  # Avoid division by zero
        adj_normalized = adj / degree

        # Aggregate neighbors
        aggregated = torch.matmul(adj_normalized, x)
        return aggregated

    def rbm_forward_pass(self, visible):
        """Forward pass through RBM"""
        hidden_activation = self.hidden_bias + torch.matmul(visible, self.W)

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


# Implementation 1: Replace CRD/CLS with RBM Attention
import torch
import torch.nn as nn
import torch.nn.functional as F
import time

class RBMNet(torch.nn.Module):
    """
    Network using RBM attention instead of CRD/CLS
    (with operation timing instrumentation)
    """

    def __init__(self, dataset, hidden_dim=64, n_heads=2, dropout=0.6):
        super(RBMNet, self).__init__()

        self.rbm_layer1 = EfficientRBMAttentionLayer(
            dataset.num_features, hidden_dim, n_hidden_units=n_heads,
            is_concat=True, dropout=dropout
        )

        self.rbm_layer2 = EfficientRBMAttentionLayer(
            hidden_dim * n_heads, dataset.num_classes, n_hidden_units=1,
            is_concat=False, dropout=dropout
        )
        print(f"RBM net using attention with {ConditionalSampler.__name__} sampler and method {method.name}")

    def reset_parameters(self):
        for layer in [self.rbm_layer1, self.rbm_layer2]:
            for param in layer.parameters():
                if param.dim() > 1:
                    nn.init.xavier_uniform_(param)
                else:
                    nn.init.zeros_(param)

    def forward(self, data):
        t_total = time.time()
        x, edge_index = data.x, data.edge_index

        # First RBM attention layer
        t1 = time.time()
        x = self.rbm_layer1(x, edge_index)
        debug(f"[Layer1 RBM] Time: {time.time() - t1:.4f} s")

        # ReLU activation
        t_relu = time.time()
        x = F.relu(x)
        debug(f"[ReLU] Time: {time.time() - t_relu:.4f} s")

        # Second RBM attention layer
        t2 = time.time()
        x = self.rbm_layer2(x, edge_index)
        debug(f"[Layer2 RBM] Time: {time.time() - t2:.4f} s")

        # Log-softmax output
        t_softmax = time.time()
        x = F.log_softmax(x, dim=1)
        debug(f"[LogSoftmax] Time: {time.time() - t_softmax:.4f} s")

        debug(f"[RBMNet] Total forward time: {time.time() - t_total:.4f} s")
        return x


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
            dataset.num_features, hidden_dim, k_steps=k_steps, dropout=dropout,
            alpha=alpha, residual=residual, forward_sampling=forward_sampling,
            backward_sampling=backward_sampling, method=method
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
            hidden_dim, dataset.num_classes, k_steps=k_steps, dropout=0.0,
            alpha=alpha, residual=residual, forward_sampling=forward_sampling,
            backward_sampling=backward_sampling, method=method
        ))

        # Batch normalization layers
        self.batch_norms = nn.ModuleList([
            nn.BatchNorm1d(hidden_dim) for _ in range(num_layers - 1)
        ])
        print(f"\n")
            #f"RBM CONV net using contrastive divergence with {ConditionalSampler.__name__} sampler and method {method.name}")

    def reset_parameters(self):
        for layer in self.layers:
            nn.init.xavier_uniform_(layer.W.data, gain=1.414)
            nn.init.zeros_(layer.visible_bias.data)
            nn.init.zeros_(layer.hidden_bias.data)
            nn.init.ones_(layer.neighbor_weight.data)

    def forward(self, data):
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
            x = F.relu(x)  # + 0.1 * x  # ELU with small residual

        # Output layer
        x = self.layers[-1](x, edge_index)
        x = F.log_softmax(x, dim=1)

        return x


# Hybrid implementation combining both approaches
class HybridRBMNet(torch.nn.Module):
    """
    Network combining RBM attention and RBM convolution
    """

    def __init__(self, dataset, hidden_dim=64, n_heads=4, dropout=0.6, k_steps=1):
        super(HybridRBMNet, self).__init__()

        # RBM convolution for feature transformation
        self.rbm_conv = RBMContrastiveDivergenceLayer(
            dataset.num_features, hidden_dim, k_steps=k_steps, dropout=dropout
        )

        # RBM attention for final classification
        self.rbm_attention = EfficientRBMAttentionLayer(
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



def get_model(model_name, dataset, k, alpha=0.5, residual=0.5,
              forward_sampling='gumbel_softmax',backward_sampling='sigmoid',
              **kwargs):
    if alpha is None:
        print("Using default alpha value of 0.5")
        alpha = 0.5
    if residual is None:
        print("Using default residual value of 0.5")
        residual = 0.5
    if model_name == 'RBMNet':
        return RBMNet(dataset, **kwargs)
    elif model_name == 'RBMConvNet':
        return RBMConvNet(dataset, k_steps=k, alpha=alpha,residual=residual,
                          forward_sampling=forward_sampling,
                          backward_sampling=backward_sampling,
                          **kwargs)
    elif model_name == 'HybridRBMNet':
        return HybridRBMNet(dataset, k_steps=k, **kwargs)
    else:
        raise ValueError(f"Unknown model name: {model_name}")

# Example usage:
"""
# For RBM attention-based network
model1 = RBMNet(dataset, hidden_dim=64, n_heads=8, dropout=0.6)

# For RBM convolution-based network  
model2 = RBMConvNet(dataset, hidden_dim=64, dropout=0.6, k_steps=1)

# For hybrid approach
model3 = HybridRBMNet(dataset, hidden_dim=64, n_heads=4, dropout=0.6, k_steps=1)
"""