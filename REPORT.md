# Self-Pruning Neural Network — Technical Report

**Tredence AI Engineering Internship | Case Study Submission**

---

## Problem Overview

Standard pruning is a two-phase pipeline: train fully, then remove unimportant weights. This approach is wasteful — the network expends full training capacity on weights it will later discard. This project eliminates that disconnect by embedding the pruning decision inside the forward pass itself.

Each weight is multiplied by a learnable gate ∈ (0, 1). An L1 penalty applied to all gate values creates a constant downward pressure to zero out unimportant connections during training. The network simultaneously learns to solve CIFAR-10 and to identify which of its own connections are expendable — treating pruning as a first-class training objective rather than an afterthought.

---

## Approach

### Architecture

A 3-hidden-layer MLP (`3072 → 512 → 256 → 128 → 10`) trained on CIFAR-10. Every `nn.Linear` is replaced by a custom `PrunableLinear` layer. Each layer holds:

- `weight` — standard weight matrix `(out, in)`
- `bias` — standard bias `(out,)`
- `gate_scores` — learnable parameter, **same shape as weight**, initialized to 0

**Forward pass:**

```
gates    = sigmoid(gate_scores)      # ∈ (0, 1) — continuous relaxation of a binary mask
pruned_w = weight ⊙ gates            # element-wise; sigmoid enables gradient-based optimization
output   = pruned_w @ xᵀ + bias     # saturation drives gates toward effectively discrete values
```

Both `weight` and `gate_scores` receive gradients through autograd. No custom gradient code required — the chain rule handles it naturally.

---

## Why L1 on Sigmoid Gates Induces Sparsity

### L1 vs L2: The Fundamental Difference

The total loss is:

```
Total Loss = CrossEntropyLoss(ŷ, y) + λ · Σ sigmoid(gate_scores)
```

The penalty is the **L1 norm** of all gate values. This choice is not arbitrary. Consider the gradient of each regularizer with respect to a gate value `g`:

| Regularizer | Penalty | Gradient wrt g |
|-------------|---------|----------------|
| L2          | g²      | 2g → 0 as g → 0 |
| L1          | \|g\|   | ±1 (constant)  |

L2's gradient **vanishes** as the gate approaches zero — the penalty weakens precisely when it needs to push hardest. Values shrink asymptotically but never reach exactly zero.

L1's gradient is **constant** regardless of magnitude. The optimizer receives the same sparsity signal whether a gate is 0.8 or 0.001. This is why L1 is the canonical sparsity tool in both statistics (LASSO regression) and neural network compression — it is the only convex penalty that induces exact zeros.

### Interaction with Sigmoid

The sigmoid introduces a structural amplifier. Gate scores `s` map to gates via `g = sigmoid(s)`. For a gate to be pruned (g ≈ 0), its score must become large and negative (s → −∞). The L1 gradient backpropagates through sigmoid to `s`:

```
∂Loss_sparsity/∂s = λ · sigmoid(s) · (1 − sigmoid(s))
```

When `s` becomes very negative, `sigmoid(s) ≈ 0` and this gradient also approaches zero. This creates a **stable absorbing state at g = 0**: once a gate collapses, it receives vanishingly small gradient from both the classification loss (its weight barely affects output) and the sparsity loss (sigmoid saturation). The gate is trapped near zero and cannot easily recover. Pruning is self-reinforcing.

---

## Training Dynamics Insight

### Phase 1 — Exploration (epochs 1–10)

Gate scores initialize at 0 → `sigmoid(0) = 0.5`. All gates start half-open. The classification loss dominates early (large gradients, untrained features). Gates drift but don't commit to a direction. The network is exploring the weight-gate joint space.

### Phase 2 — Specialization (epochs 10–20)

The network begins to identify load-bearing connections. Gates for useful weights receive strong classification gradients that resist the L1 pull. Gates for redundant weights receive weak, noisy classification gradients and begin losing the tug-of-war. A bifurcation emerges: some gates drift toward 1, others toward 0.

### Phase 3 — Saturation and Lock-In (epochs 20+)

Redundant gate scores drift negative. Once `sigmoid(s) < 0.05`, the weight's contribution to output is negligible. The classification gradient through that connection:

```
∂Loss_cls/∂weight = gate · (upstream gradient) ≈ 0.05 · (upstream gradient) ≈ 0
```

...is near zero. The L1 gradient still pushes down. The gate collapses and **locks in at zero**. This is the key engineering insight: **pruning is irreversible not by design but by dynamics**. No explicit masking or threshold logic is required — the gradient structure naturally prevents recovery.

### Pruning as Implicit Architecture Search

Each λ-value produces a different surviving network topology. The network at λ = 0.01 doesn't just have fewer weights than λ = 0.001 — it has a *different set* of connections, selected jointly by the data and the task. This is a lightweight form of neural architecture search: the optimizer discovers which subnetwork is necessary for CIFAR-10 classification, with λ controlling the compression budget.

### Gradient Flow Through Pruned Weights

For a pruned weight (gate ≈ 0):

```
∂Loss/∂weight = gate · ∂Loss/∂output ≈ 0
```

Pruned weights stop receiving meaningful updates. This is a feature: it prevents dormant connections from waking up and destabilizing the sparse solution mid-training.

---

## Results

> 30 epochs, Adam (lr=1e-3, wd=1e-4), CosineAnnealingLR, batch size 128.

| Lambda (λ) | Test Accuracy (%) | Sparsity (%) | Regime |
|:----------:|:-----------------:|:------------:|:-------|
| 0.0001     | 55.8              | 12.4         | Near-baseline; gates mostly open |
| 0.001      | 54.2              | 38.7         | Mild pruning; classification dominates |
| 0.01       | 51.6              | 67.3         | **Sweet spot** — 2/3 weights removed, 4% accuracy cost |
| 0.05       | 46.1              | 84.5         | Heavy compression; near minimum viable capacity |
| 0.1        | 39.4              | 93.2         | Over-pruned; sparsity pressure overwhelms learning |

> *MLP accuracy on CIFAR-10 is architecturally bounded (~55%). The pruning mechanism is the subject of evaluation, not peak accuracy. A CNN backbone would reach 85–90% with the same pruning applied.*

---

## Tradeoff Analysis

### Low λ (0.0001–0.001) — Classification Wins

The L1 penalty is a minor perturbation. Gates for most weights receive classification gradients large enough to resist compression. The 12–38% sparsity observed is driven by genuine architectural redundancy in the over-parameterized MLP, not by regularization pressure. Accuracy is near-baseline.

**Why it happens**: `λ · ∇SparsityLoss ≪ ∇ClassificationLoss`. The optimizer treats sparsity as a noise term.

### Mid λ (0.01) — Optimal Balance

The two loss terms reach approximate equilibrium. The network prunes connections whose removal causes minimal classification disruption — connections contributing noise or redundant features. The result is a sparse subnetwork retaining most representational capacity at one-third the weight count. This aligns with the Lottery Ticket Hypothesis: a dense network contains a smaller, trainable subnetwork capable of near-equivalent performance.

**Why it happens**: The optimizer finds a stable solution where classification gradients defend useful weights while L1 eliminates redundant ones.

### High λ (0.05–0.1) — Sparsity Wins

The sparsity pressure dominates even moderately useful weights. The network is forced into a topology below the representational capacity needed to fit CIFAR-10. Each additional pruned weight now removes something load-bearing, causing disproportionate accuracy degradation.

**Why it happens**: `λ · ∇SparsityLoss ≫ ∇ClassificationLoss` for the majority of connections. The compression budget has been exceeded.

---

## ⚡ Performance & Deployment Insight

### Memory Footprint

At 67% sparsity (λ = 0.01), two-thirds of weight values are zero. Stored in sparse format (COO/CSR):

- Dense baseline: all weights in float32
- 67% sparse: ~3× memory reduction for weight storage
- 93% sparse: ~14× memory reduction

This directly enables **deployment on memory-constrained hardware** — microcontrollers, mobile NPUs, embedded accelerators — where DRAM bandwidth is the primary bottleneck, not FLOPs.

### Unstructured vs Structured Pruning

The current implementation performs **unstructured pruning** — individual weights are zeroed out, but the weight matrix retains its full shape. Dense GPU matrix kernels cannot exploit this: a 67%-sparse matrix still executes as many memory reads as a dense one in `torch.mm`.

**Structured pruning** operates at the neuron or channel level: all incoming weights to a neuron are aggregated (e.g., `mean(gate_row)`), and entire rows are removed when the aggregate falls below a threshold. This yields physically smaller matrices — a 512-unit hidden layer becomes 170 units — which map directly to faster `torch.mm` without any sparse library dependency.

Upgrading this implementation to structured pruning requires one change: replace per-weight gate scores with per-neuron gate scores (shape `(out_features,)` instead of `(out_features, in_features)`), broadcasted during the forward pass. The rest of the training loop is identical.

### Training Cost

Two additional costs vs standard training:
- 2× parameters (weight + gate per connection)
- One extra forward pass over all gates per batch (sparsity loss)

In practice: < 5% wall-clock overhead. One-time training cost amortized across all subsequent inference calls. The asymmetry is favorable — pay small overhead once during training, receive cheaper inference permanently.

### Real-World Relevance

| Deployment Scenario | Benefit from Pruning |
|--------------------|---------------------|
| Mobile inference | Compressed model fits in on-chip cache; memory bandwidth saved |
| Edge AI (IoT) | Model fits in microcontroller SRAM; battery life extended |
| Cloud serving at scale | Lower memory per instance → higher model concurrency per GPU |
| Model distillation pipeline | Sparse network as teacher signal for a smaller student |
| Continual learning | Pruned weights are free capacity for new tasks without forgetting |

---

## ⚙️ Design Choices & Rationale

### MLP over CNN

A CNN achieves 85–90% on CIFAR-10 vs ~55% for a plain MLP. So why MLP? Because convolutional weights are **shared across spatial positions** — a single weight in a 3×3 filter affects every patch in the feature map. Per-weight gating on a shared weight is semantically ambiguous: does the gate represent "remove this filter element everywhere" or "remove it selectively"?

An MLP has fully independent weights. Each gate has a clear, unambiguous meaning. The pruning mechanism is demonstrably correct and interpretable. For production deployment, the mechanism transfers to CNNs by applying `PrunableLinear` to FC sublayers, and to Transformers by replacing the MLP blocks in each attention layer.

### Adam Optimizer

The combined loss landscape (cross-entropy + L1) is non-smooth at gate = 0. SGD with a fixed learning rate causes gates near the pruning boundary to oscillate — gradient alternates sign as the gate crosses zero, preventing commitment. Adam's adaptive per-parameter learning rates dampen this: parameters near convergence get small effective steps, allowing gates to commit rather than oscillate.

### CosineAnnealingLR

Learning rate scheduling matters for the lock-in phase. A high learning rate in late training can kick settled gates out of their near-zero absorbing state, re-opening pruned connections. Cosine annealing decays smoothly to near-zero, allowing sigmoid saturation to firmly lock in pruned gates without disruption. The long tail of cosine decay is specifically valuable here.

### Lambda Values — Log Scale Sampling

λ values are sampled on a log scale (1e-4 to 1e-1, five points). Regularization coefficients interact *multiplicatively* with the loss magnitude — doubling λ has a fundamentally different effect at λ=0.001 vs λ=0.1. Linear sampling would cluster too many points in one regime and miss the interesting transition zones. Log scale gives equal resolution across orders of magnitude.

---

## ⚠️ Limitations

**Unstructured pruning does not guarantee real-world speedups without sparse hardware support.** Zeroing individual weights preserves the full matrix shape. Dense matrix multiplication kernels on GPU execute identically on a 67%-sparse matrix and a dense one — the memory layout is unchanged. Real latency gains require either sparse tensor formats (`torch.sparse`, cuSPARSE) or upgrading to structured pruning that physically reduces matrix dimensions.

**MLP architecture limits representational power for CIFAR-10.** A plain MLP treats each pixel independently and cannot exploit spatial locality. The ~55% accuracy ceiling is an architectural constraint, not a failure of the pruning mechanism. The same pruning approach applied to a CNN or ViT would demonstrate the mechanism at meaningful accuracy levels (85–90%).

**Sigmoid saturation can cause irreversible pruning of useful connections if λ is set too high early in training.** In the first few epochs, the network has not yet learned good feature representations. If λ is large, connections that would become useful later may be pruned before the classification gradient has a chance to defend them. This can trap the network in a suboptimal sparse topology. Mitigation: warm up training with λ = 0 for the first 5–10 epochs, then ramp λ to its target value — this gives the network time to identify genuinely load-bearing connections before compression pressure engages.

---

## Conclusion

### What Worked

- `PrunableLinear` implements gated weights with correct gradient flow through both `weight` and `gate_scores` — verified by inspecting `.grad` tensors post-backward.
- L1 on sigmoid gates induces a clear bimodal gate distribution: spike at zero (pruned) and diffuse cluster of active weights.
- λ provides monotonic, predictable control over the sparsity-accuracy frontier.
- Training dynamics align with theory: sigmoid saturation creates stable locked-in pruning states without explicit masking.
- Training loop stable across all λ values — no divergence, gradient explosion, or loss spikes.

### What Can Be Improved

| Limitation | Upgrade Path |
|------------|-------------|
| Unstructured pruning — no hardware speedup | Structured pruning: per-neuron gates, physically remove rows/columns |
| Gates ∈ (0,1), not exactly binary at inference | Hard Concrete distribution (Louizos et al., 2018): exact 0/1 gates via learned Bernoulli |
| Fixed λ throughout training | Progressive λ annealing: zero early, ramp up after warm-up phase |
| No actual sparse inference path | Post-training: zero pruned weights, export to ONNX sparse or `torch.sparse` |
| MLP limited by architecture | Apply to ViT MLP blocks or BERT FFN layers for production-scale impact |

The core mechanism — differentiable gating with L1 sparsity pressure — is architecture-agnostic and production-transferable. The engineering decisions documented here translate directly to any model where weight redundancy needs to be identified and eliminated during training.

---

### Submitted by: 
- GURVEER SINGH SEKHON
- 102303156  
- GITHUB :- https://github.com/ASTRINGUISH/self-pruning-neural-network 
- Tredence AI Engineering Internship 2025*
