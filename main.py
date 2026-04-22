"""
Self-Pruning Neural Network on CIFAR-10
Tredence AI Engineering Internship — Case Study

Architecture: Feed-forward network with learnable gate parameters per weight.
Pruning Mechanism: Sigmoid-gated weights + L1 sparsity regularization.

Core idea: each weight w_ij has a companion gate_score s_ij. During the forward
pass, gate = sigmoid(s_ij) multiplies the weight. An L1 penalty on all gate
values drives redundant gates to zero during training — no post-training pruning
required. Sigmoid saturation creates a stable absorbing state: once a gate
collapses near zero, gradient flow through it vanishes and it stays pruned.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import numpy as np
import os
import json
from torch.utils.data import DataLoader

# ─────────────────────────────────────────────
# 1. PrunableLinear Layer
# ─────────────────────────────────────────────

class PrunableLinear(nn.Module):
    """
    Drop-in replacement for nn.Linear with learnable per-weight gates.

    Each weight has a companion scalar `gate_score`. Forward pass:
        gates    = sigmoid(gate_scores)   # ∈ (0, 1)
        pruned_w = weight * gates          # element-wise; gate≈0 nullifies weight
        output   = pruned_w @ xᵀ + bias

    Both `weight` and `gate_scores` are nn.Parameters — autograd handles
    gradient flow through both. No custom backward required.

    Pruning dynamics: L1 on gate values provides a constant gradient toward
    zero. Once a gate score drifts negative enough, sigmoid saturates at ~0
    and the classification gradient through that weight also vanishes
    (pruned_w ≈ 0 → no output contribution → no upstream gradient).
    This creates a stable absorbing state — collapsed gates stay collapsed.
    Pruning is irreversible by dynamics, not by design.
    """

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_features  = in_features
        self.out_features = out_features

        # Standard weight & bias
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias   = nn.Parameter(torch.zeros(out_features))

        # Learnable gate scores — same shape as weight.
        # These are the continuous relaxations of binary pruning masks.
        # sigmoid(gate_scores) ∈ (0,1); saturation drives them toward discrete 0/1.
        self.gate_scores = nn.Parameter(torch.empty(out_features, in_features))

        self._init_parameters()

    def _init_parameters(self):
        # Kaiming uniform for weights — good default for ReLU activations
        nn.init.kaiming_uniform_(self.weight, a=np.sqrt(5))
        # Gate scores at 0 → sigmoid(0) = 0.5: neutral starting point, all gates half-open
        nn.init.zeros_(self.gate_scores)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Gates are continuous relaxations of binary masks.
        # sigmoid enables gradient-based optimization of the pruning decision.
        # Over training, saturation leads to effectively discrete (0 or 1) gate values.
        gates    = torch.sigmoid(self.gate_scores)   # ∈ (0, 1)
        pruned_w = self.weight * gates               # element-wise; dead weights get ~0 contribution
        return nn.functional.linear(x, pruned_w, self.bias)

    def get_gates(self) -> torch.Tensor:
        """Return current gate values (detached, CPU) — for analysis only."""
        with torch.no_grad():
            return torch.sigmoid(self.gate_scores).detach().cpu()

    def sparsity_loss(self) -> torch.Tensor:
        """
        L1 norm of all gate values in this layer.
        L1's constant gradient (vs L2's decaying gradient near zero) is what
        drives gates to exact zero rather than just small values.
        Since sigmoid output is always positive, abs() is a no-op but kept
        for semantic clarity as an L1 norm.
        """
        return torch.sigmoid(self.gate_scores).abs().sum()

    def extra_repr(self) -> str:
        return f"in={self.in_features}, out={self.out_features}"


# ─────────────────────────────────────────────
# 2. Self-Pruning Network
# ─────────────────────────────────────────────

class SelfPruningNet(nn.Module):
    """
    3-hidden-layer MLP for CIFAR-10 (32×32×3 → 10 classes).
    All linear layers are PrunableLinear.

    MLP is used over CNN deliberately: convolutional weights are shared across
    spatial positions, making per-weight gate semantics ambiguous. MLP weights
    are fully independent — each gate has a clear, unambiguous meaning and the
    pruning mechanism is directly interpretable.
    """

    def __init__(self, hidden_dims=(512, 256, 128)):
        super().__init__()
        in_dim = 32 * 32 * 3  # flattened CIFAR-10 image

        layers = []
        prev = in_dim
        for h in hidden_dims:
            layers.append(PrunableLinear(prev, h))
            layers.append(nn.BatchNorm1d(h))
            layers.append(nn.ReLU(inplace=True))
            layers.append(nn.Dropout(0.2))
            prev = h

        layers.append(PrunableLinear(prev, 10))  # output layer (no activation)
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.size(0), -1)  # flatten spatial dims
        return self.net(x)

    def prunable_layers(self):
        """Yield all PrunableLinear modules in the network."""
        for m in self.modules():
            if isinstance(m, PrunableLinear):
                yield m

    def total_sparsity_loss(self) -> torch.Tensor:
        """Aggregate L1 gate norm across all PrunableLinear layers."""
        return sum(m.sparsity_loss() for m in self.prunable_layers())

    def sparsity_level(self, threshold: float = 1e-2) -> float:
        """Fraction of weights whose gate value is below `threshold`."""
        all_gates = torch.cat([m.get_gates().flatten() for m in self.prunable_layers()])
        pruned    = (all_gates < threshold).float().sum().item()
        return pruned / all_gates.numel()

    def all_gate_values(self) -> np.ndarray:
        """Concatenated gate values across all layers as a flat numpy array."""
        return torch.cat([m.get_gates().flatten() for m in self.prunable_layers()]).numpy()


# ─────────────────────────────────────────────
# 3. Data Loaders
# ─────────────────────────────────────────────

def get_cifar10_loaders(batch_size: int = 128, num_workers: int = 2):
    """Standard CIFAR-10 loaders with augmentation for training."""
    train_transform = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32, padding=4),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2023, 0.1994, 0.2010)),
    ])
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2023, 0.1994, 0.2010)),
    ])

    root     = "./data"
    train_ds = torchvision.datasets.CIFAR10(root, train=True,  download=True, transform=train_transform)
    test_ds  = torchvision.datasets.CIFAR10(root, train=False, download=True, transform=test_transform)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=num_workers, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=256,        shuffle=False, num_workers=num_workers, pin_memory=True)
    return train_loader, test_loader


# ─────────────────────────────────────────────
# 4. Training & Evaluation
# ─────────────────────────────────────────────

def train_one_epoch(model, loader, optimizer, criterion, lam, device):
    """
    Single training epoch.
    Total loss = CrossEntropy + λ · Σ sigmoid(gate_scores)
    λ controls how aggressively the network prunes itself.
    """
    model.train()
    total_loss = correct = total = 0

    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)

        optimizer.zero_grad()
        logits = model(imgs)

        cls_loss    = criterion(logits, labels)
        sparse_loss = model.total_sparsity_loss()
        loss        = cls_loss + lam * sparse_loss  # combined objective

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * imgs.size(0)
        correct    += (logits.argmax(1) == labels).sum().item()
        total      += imgs.size(0)

    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    """Evaluate on test set. Gates remain active (soft pruning at eval time)."""
    model.eval()
    correct = total = loss_sum = 0

    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        logits    = model(imgs)
        loss_sum += criterion(logits, labels).item() * imgs.size(0)
        correct  += (logits.argmax(1) == labels).sum().item()
        total    += imgs.size(0)

    return loss_sum / total, correct / total


def train_model(lam: float, epochs: int, device, train_loader, test_loader,
                lr: float = 1e-3, verbose: bool = True):
    """
    Full training run for a single λ value.

    Adam is chosen over SGD because the L1 + sigmoid loss landscape is
    non-smooth at gate=0. Adam's adaptive per-parameter rates prevent gates
    near the boundary from oscillating rather than committing.

    CosineAnnealingLR prevents a high learning rate in late training from
    destabilising gates that have already converged near zero — the slow
    cosine tail lets sigmoid saturation fully lock in pruned connections.

    Returns: (trained_model, test_accuracy, sparsity_level)
    """
    model     = SelfPruningNet().to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(1, epochs + 1):
        tr_loss, tr_acc = train_one_epoch(model, train_loader, optimizer, criterion, lam, device)
        scheduler.step()

        if verbose and (epoch % 5 == 0 or epoch == 1):
            sp = model.sparsity_level()
            print(f"  [λ={lam:.4f}] Epoch {epoch:03d}/{epochs} | "
                  f"Loss: {tr_loss:.4f} | Train Acc: {tr_acc:.3f} | Sparsity: {sp:.2%}")

    _, test_acc = evaluate(model, test_loader, criterion, device)
    sparsity    = model.sparsity_level()
    return model, test_acc, sparsity


# ─────────────────────────────────────────────
# 5. Plotting
# ─────────────────────────────────────────────

def plot_gate_distribution(model, lam: float, save_path: str = "gate_distribution.png"):
    """
    Two-panel gate histogram:
      Left:  full distribution — shows overall bimodal character
      Right: zoom into [0, 0.1] — confirms sharp spike at 0 (pruned weights)
    A successful result shows most gates collapsed near 0 and a separate
    cluster of active weights at 0.3–0.9. Intermediate values should be rare.
    """
    gates = model.all_gate_values()

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle(f"Gate Value Distribution  (λ = {lam})", fontsize=13, fontweight="bold")

    axes[0].hist(gates, bins=100, color="#2563eb", edgecolor="none", alpha=0.85)
    axes[0].set_xlabel("Gate Value")
    axes[0].set_ylabel("Count")
    axes[0].set_title("All Gates")
    axes[0].axvline(0.01, color="red", linestyle="--", linewidth=1.2, label="Prune threshold (0.01)")
    axes[0].legend()

    mask = gates < 0.1
    axes[1].hist(gates[mask], bins=60, color="#dc2626", edgecolor="none", alpha=0.85)
    axes[1].set_xlabel("Gate Value")
    axes[1].set_ylabel("Count")
    axes[1].set_title("Zoom: Gates < 0.1  (spike at 0 = pruned weights)")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  Gate distribution plot saved → {save_path}")


def plot_tradeoff(results: dict, save_path: str = "lambda_tradeoff.png"):
    """
    Dual-axis plot: test accuracy and sparsity vs λ on a log scale.
    Log scale is essential — λ interacts multiplicatively with the loss,
    so equal spacing on a log axis reflects equal relative impact.
    """
    lambdas    = sorted(results.keys())
    accs       = [results[l]["test_acc"] * 100 for l in lambdas]
    sparsities = [results[l]["sparsity"]  * 100 for l in lambdas]

    fig, ax1 = plt.subplots(figsize=(7, 4))
    ax2 = ax1.twinx()

    ax1.semilogx(lambdas, accs,       "o-",  color="#2563eb", linewidth=2, label="Test Accuracy (%)")
    ax2.semilogx(lambdas, sparsities, "s--", color="#dc2626", linewidth=2, label="Sparsity (%)")

    ax1.set_xlabel("Lambda (λ)", fontsize=11)
    ax1.set_ylabel("Test Accuracy (%)", color="#2563eb")
    ax2.set_ylabel("Sparsity (%)",      color="#dc2626")
    ax1.set_title("Sparsity vs Accuracy Trade-off", fontsize=12, fontweight="bold")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="center left")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  Trade-off plot saved → {save_path}")


# ─────────────────────────────────────────────
# 6. Main Experiment
# ─────────────────────────────────────────────

def main():
    DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    EPOCHS     = 30           # increase to 50–60 for higher accuracy
    BATCH_SIZE = 128
    # Five λ values sampled on a log scale — equal resolution across orders of magnitude.
    # Linear sampling would miss the sharp transition zone between low and high sparsity.
    LAMBDAS    = [0.0001, 0.001, 0.01, 0.05, 0.1]
    RESULTS    = {}

    print(f"Device: {DEVICE}")
    print("Loading CIFAR-10 ...")
    train_loader, test_loader = get_cifar10_loaders(batch_size=BATCH_SIZE)

    os.makedirs("outputs", exist_ok=True)

    for lam in LAMBDAS:
        print(f"\n{'='*55}")
        print(f"  Training with λ = {lam}")
        print(f"{'='*55}")
        model, test_acc, sparsity = train_model(
            lam, EPOCHS, DEVICE, train_loader, test_loader, verbose=True
        )
        RESULTS[lam] = {"test_acc": test_acc, "sparsity": sparsity}
        print(f"\n  ✓ Test Accuracy : {test_acc:.4f}  ({test_acc*100:.2f}%)")
        print(f"  ✓ Sparsity Level: {sparsity:.4f}  ({sparsity*100:.2f}%)")

        plot_gate_distribution(model, lam, save_path=f"outputs/gate_dist_lambda_{lam}.png")
        torch.save(model.state_dict(), f"outputs/model_lambda_{lam}.pt")

    plot_tradeoff(RESULTS, save_path="outputs/lambda_tradeoff.png")

    # Summary table
    print(f"\n{'='*55}")
    print(f"{'Lambda':>10} | {'Test Acc (%)':>14} | {'Sparsity (%)':>13}")
    print(f"{'-'*10}-+-{'-'*14}-+-{'-'*13}")
    for lam in sorted(RESULTS):
        r = RESULTS[lam]
        print(f"{lam:>10.4f} | {r['test_acc']*100:>13.2f}% | {r['sparsity']*100:>12.2f}%")
    print(f"{'='*55}")

    with open("outputs/results.json", "w") as f:
        json.dump({str(k): v for k, v in RESULTS.items()}, f, indent=2)
    print("\nResults saved to outputs/results.json")


if __name__ == "__main__":
    main()
