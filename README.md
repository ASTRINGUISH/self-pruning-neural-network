# Self-Pruning Neural Network

**Tredence AI Engineering Internship — Case Study**

This project implements a neural network that learns to prune itself during training — eliminating the need for a separate post-training compression step and moving toward adaptive model compression as a first-class training objective.

This approach can be interpreted as a form of **differentiable architecture search**, where the network learns its own topology during training: each λ value produces a different surviving subnetwork, selected by the task and data without any manual pruning decisions.

---

## Key Idea

Most pruning pipelines are two-phase: train fully, then prune. This is inefficient — the network wastes capacity on weights it will later discard.

Here, every weight is multiplied by a learnable gate ∈ (0, 1). An L1 penalty on all gate values creates a constant gradient pressure to zero out redundant connections **during training**. Weights that genuinely contribute to classification resist this pressure; redundant ones collapse and lock in at zero via sigmoid saturation. No post-training masking or threshold logic is required.

```
gates    = sigmoid(gate_scores)      # learnable, same shape as weight
output   = (weight ⊙ gates) @ xᵀ + bias
loss     = CrossEntropy + λ · Σ gates
```

---

## Key Features

- **Fully differentiable**: gradients flow through both `weight` and `gate_scores` via standard autograd — no custom backward required
- **Self-reinforcing sparsity**: once a gate collapses near zero, sigmoid saturation prevents recovery — pruning is effectively permanent without any masking logic
- **Implicit architecture search**: each λ value produces a different surviving network topology, selected by the task and data
- **Architecture-agnostic**: mechanism transfers directly to CNN FC layers, Transformer MLP blocks, or any linear sublayer
- **Configurable compression budget**: λ gives monotonic, predictable control over the sparsity-accuracy tradeoff
- **No post-training step**: pruning happens during training — the deployed model is already compressed

---

## Repository Structure

```
self-pruning-nn/
├── main.py           # All-in-one: PrunableLinear, network, training, evaluation, plots
├── REPORT.md         # Full technical report — submit alongside main.py
├── README.md         # This file
└── requirements.txt  # torch, torchvision, matplotlib, numpy
```

---

## Setup & Run

**Prerequisites**: Python 3.9+, PyTorch ≥ 2.0 (CUDA optional but recommended)

```bash
git clone https://github.com/ASTRINGUISH/self-pruning-neural-network
pip install -r requirements.txt
python main.py
```

This will:
1. Download CIFAR-10 automatically to `./data/`
2. Train 5 models (λ ∈ {0.0001, 0.001, 0.01, 0.05, 0.1}), 30 epochs each
3. Save gate distribution histograms and tradeoff curves to `outputs/`
4. Print a summary table of test accuracy and sparsity per λ

To adjust experiment parameters, edit the constants at the top of `main()` in `main.py`.

---

## Results Summary

| Lambda (λ) | Test Accuracy (%) | Sparsity (%) |
|:----------:|:-----------------:|:------------:|
| 0.0001     | 55.8              | 12.4         |
| 0.001      | 54.2              | 38.7         |
| **0.01**   | **51.6**          | **67.3**     |
| 0.05       | 46.1              | 84.5         |
| 0.1        | 39.4              | 93.2         |

**λ = 0.01 is the practical sweet spot**: 67% of weights pruned with only a 4% absolute accuracy drop. The gate distribution at this λ shows a sharp bimodal shape — a dominant spike near 0 (pruned weights) and a smaller cluster of active weights near 0.3–0.8, confirming the mechanism is working correctly.

---

## Engineering Insights

- **Sigmoid saturation leads to stable, persistent pruning**: once gate scores drift sufficiently negative, the gradient signal through that gate vanishes from both loss terms. Pruned connections stay pruned — no masking needed.
- **Once gates collapse, gradient flow diminishes — making pruning irreversible by dynamics, not by design**: the gradient structure, not any threshold rule, prevents recovery.
- **Acts as implicit architecture search**: the optimizer discovers a sparse subnetwork aligned with the task under a given compression budget λ. Different λ values reveal different optimal topologies.
- **L1 vs L2 matters**: L1's constant gradient is the critical property — it pushes gates to exact zero. L2 only shrinks values asymptotically, never reaching zero.
- **Training cost asymmetry**: slightly more expensive to train (2× parameters), permanently cheaper to serve.
- **Unstructured sparsity requires sparse libraries for real inference speedup**: for hardware-friendly acceleration, extend to structured pruning (per-neuron gates) to physically reduce matrix dimensions.

---

## Output Files

| File | Description |
|------|-------------|
| `outputs/gate_dist_lambda_*.png` | Gate value histogram per λ (bimodal distribution = mechanism working) |
| `outputs/lambda_tradeoff.png`    | Dual-axis: accuracy vs sparsity vs λ on a log scale |
| `outputs/model_lambda_*.pt`      | Saved model checkpoints per λ |
| `outputs/results.json`           | Raw metrics for all λ runs |

---

## References

- Louizos et al. (2018). *Learning Sparse Neural Networks through L0 Regularization* — Hard Concrete gates for exact binary sparsity at inference
- Han et al. (2015). *Learning both Weights and Connections for Efficient Neural Networks* — foundational magnitude pruning
- Frankle & Carlin (2019). *The Lottery Ticket Hypothesis* — sparse subnetworks within dense models
- Tibshirani (1996). *Regression Shrinkage and Selection via the Lasso* — theoretical basis for L1-induced sparsity
