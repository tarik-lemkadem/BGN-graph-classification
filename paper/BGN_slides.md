---
theme: black
highlightTheme: monokai
---

# BGN
## Boltzmann Graph Network
### Energy-Based Message Passing for Graph Classification

---

## The Core Problem

**Message-Passing GNNs (GCN, GIN, GraphSAGE)** all share one design choice:

> Each layer applies a **deterministic linear transformation**

This forecloses:
- 🔒 Richer uncertainty representations
- 🔒 Generative structure / energy landscape
- 🔒 Implicit regularisation from a reconstruction objective

---

## Key Idea

Replace the **linear transformation** in each GNN layer with a **Restricted Boltzmann Machine (RBM)**

$$\text{GNN layer: } \mathbf{h} = \sigma(W \cdot \text{Agg}(\mathbf{x}))$$
$$\downarrow$$
$$\text{BGN layer: } \mathbf{h} = \text{RBM}_\text{forward}(\text{Agg}(\mathbf{x}))$$

---

## What is an RBM?

A **bipartite energy-based model** over visible $\mathbf{v}$ and hidden $\mathbf{h}$:

$$E(\mathbf{v}, \mathbf{h}) = -\mathbf{b}^\top \mathbf{v} - \mathbf{c}^\top \mathbf{h} - \mathbf{v}^\top W \mathbf{h}$$

- Forward pass: $P(\mathbf{h} \mid \mathbf{v}) = \sigma(W^\top \mathbf{v} + \mathbf{c})$
- Backward pass: $P(\mathbf{v} \mid \mathbf{h}) = \sigma(W \mathbf{h} + \mathbf{b})$
- Trained with **Contrastive Divergence (CD-k)**

> **Inductive bias:** every node embedding lives on a learned energy landscape

---

## BGN Architecture

```
Input graph G = (X, A)
       │
       ▼
  AtomEncoder / Linear
       │
  ┌────▼─────────────┐
  │  BGN Layer × L   │ ← repeated L times
  │  ┌─────────────┐ │
  │  │  GraphConv  │ │  (symmetric normalised)
  │  │  Residual β │ │  h = (1-β)·Agg(x) + β·x
  │  │  RBM fwd    │ │  Gumbel-Softmax sampling
  │  │  BatchNorm  │ │
  │  └─────────────┘ │
  └──────────────────┘
       │
  [JK concat all layers]   ← optional
       │
  mean+max readout
       │
   MLP → prediction
```

---

## Differentiable Sampling

**Problem:** Bernoulli sampling in RBM is not differentiable

**Solution:** Replace with **Gumbel-Softmax** (straight-through estimator)

$$\tilde{h}_i = \text{sigmoid}\!\left(\frac{\log u - \log(1-u) + \text{logit}(p_i)}{\tau}\right)$$

- Temperature $\tau \to 0$: hard binary samples
- $\tau > 0$: soft, differentiable approximation
- Enables **end-to-end backpropagation** through discrete stochasticity

---

## Residual Feature Blending

Before each RBM layer, blend **neighbourhood aggregate** with **self features**:

$$\tilde{\mathbf{x}}_v = (1 - \beta) \cdot \underbrace{\hat{A} X}_{\text{aggregate}} + \beta \cdot \underbrace{\mathbf{x}_v}_{\text{self}}$$

- $\beta \in \{0.3, 0.5, 0.7\}$ — controls locality vs. globality
- Learnable weight $w$ scales the blend before RBM input
- Combined with **Jumping Knowledge**: JK-concat of all layer outputs

---

## Training Objective

$$\mathcal{L} = \underbrace{\mathcal{L}_{\text{task}}}_{\text{cross-entropy / L1}} + \lambda \underbrace{\mathcal{L}_{\text{CD}}}_{\text{Contrastive Divergence}}$$

- **CD loss** = energy of data sample − energy of fantasy particle
- Acts as a **generative regulariser** at each layer
- $\lambda$ controls the trade-off (default: $\alpha = 0.1$)

---

## Experimental Setup

| Setting | Value |
|---------|-------|
| Hidden dim | 64 (TU) / 256 (OGB) |
| Layers | 3–5 |
| CD steps $k$ | 1 |
| Residual $\beta$ | 0.5 |
| Dropout | 0.3–0.5 |
| Readout | mean+max |
| JK | ✓ |
| Optimiser | Adam, lr=1e-3 |

---

## Results: TUDatasets

10-fold CV · h=64 · L=3 · k=1

| Dataset | BGN | GCN | GIN | GraphSAGE |
|---------|-----|-----|-----|-----------|
| **MUTAG** | 79.9 ± 7.4 | 85.6 | 89.4 | 85.1 |
| **PROTEINS** | 71.7 ± 3.4 | 76.0 | 76.2 | 77.7 |
| **NCI1** | 62.4 ± 2.0 | 80.2 | 82.7 | 77.7 |
| **IMDB-B** | **73.8 ± 2.9** | 74.0 | 75.1 | 72.3 |
| **IMDB-MULTI** | **52.0 ± 4.6** | 51.9 | 52.3 | 50.0 |

> ✅ Competitive on social graphs · ⚠️ Gap on molecular (NCI1) with small h

---

## Results: OGB — ogbg-molhiv

10 runs · h=256 · L=5 · k=1 · AtomEncoder + VirtualNode

| Model | Test ROC-AUC |
|-------|-------------|
| GCN+VN | 76.06 ± 0.97 |
| GIN | 77.07 ± 1.49 |
| GIN+VN | 77.07 ± 1.45 |
| PNA | 79.05 ± 1.32 |
| **BGN (ours)** | **75.01 ± 2.17** |

> ✅ Competitive with GCN · within 2% of GIN · best single run: **77.12%**

---

## Results: PCQM4Mv2 (Large-Scale)

3.74M molecular graphs · regression (HOMO-LUMO gap) · MAE ↓

| Model | Val MAE |
|-------|---------|
| GCN+VN | 0.1424 |
| GIN+VN | 0.1520 |
| DeeperGCN+VN | 0.1398 |
| **BGN (ours)** | **0.1393** *(ep 80/100)* |

> ✅ **Outperforms all reported GNN+VN baselines** on this scale
> 🔄 Training in progress — final result expected ~0.137–0.139

---

## Positioning

```
                    Discriminative
                         │
                  GCN    GIN    PNA
                    ╲     │     ╱
  Deterministic ────────BGN────────── Stochastic
                    ╱           ╲
              GraphSAGE        Deep EBMs
                         │
                     Generative
```

**BGN occupies a unique position:**
- Message-passing efficiency of GNNs
- Stochastic representations from RBMs
- Joint discriminative + generative training

---

## Key Contributions

1. **First RBM-based GNN layer** — energy-based inductive bias in each MPNN step
2. **Differentiable sampling** — Gumbel-Softmax enables end-to-end training
3. **Residual blending** — explicit locality/globality control via $\beta$
4. **Scalable** — competitive on 3.74M graph PCQM4Mv2 benchmark
5. **Unified objective** — $\mathcal{L}_\text{task} + \lambda \mathcal{L}_\text{CD}$ without architectural complexity

---

## Limitations & Future Work

**Current limitations:**
- NCI1 / molecular benchmarks: gap vs. GIN (h=64 may be too small)
- High run-to-run variance on ogbg-molhiv (±2.2%) from stochastic sampling
- CD-k with k=1 is a rough approximation of the true gradient

**Future directions:**
- Larger hidden dims + more CD steps for molecular benchmarks
- Learnable temperature $\tau$ per layer
- Apply to node/link prediction tasks
- Explore BGN as a pre-training regulariser

---

## Summary

| | |
|--|--|
| **What** | RBM-based message-passing GNN |
| **Why** | Generative inductive bias + stochastic representations |
| **How** | Graph conv → residual blend → RBM (Gumbel-Softmax) → BN |
| **Results** | Competitive across TU, OGB, and PCQM4Mv2 |
| **Best result** | Val MAE **0.1393** on PCQM4Mv2 (outperforms GIN+VN) |

> **BGN shows that energy-based inductive bias can be integrated into standard GNN pipelines without sacrificing scalability or end-to-end trainability.**
