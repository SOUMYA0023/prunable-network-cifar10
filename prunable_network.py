"""
prunable_network.py
====================
Self-Pruning Neural Network for the Tredence AI Engineering Internship case study.

This script trains a fully-connected network on CIFAR-10 where EACH WEIGHT has a
learnable gate. A sparsity penalty (L1 on sigmoid gates) encourages most gates to
drift toward 0 DURING training — not as a post-training step. The user configures
the regularisation strength λ via CLI; multiple λ values are swept automatically.

Author: Soumya Suman Kar
"""

# =============================================================================
# SECTION A — Imports & Configuration (argparse)
# =============================================================================

import argparse
import random

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms


def parse_args() -> argparse.Namespace:
    """Parse all configurable hyperparameters from the command line.

    Keeping everything in argparse (rather than as module-level constants)
    ensures full reproducibility: a reader can reconstruct any run exactly
    from the printed argument values.
    """
    parser = argparse.ArgumentParser(
        description="Self-Pruning Neural Network — Tredence Case Study"
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=25,
        help="Number of training epochs per λ run (default: 25)",
    )
    parser.add_argument(
        "--lambda_values",
        nargs="+",
        type=float,
        default=[1e-4, 1e-3, 1e-2],
        help="Sparsity regularization strength values to sweep (default: 1e-4 1e-3 1e-2)",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-3,
        help="Adam learning rate (default: 1e-3)",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=128,
        help="Mini-batch size for DataLoader (default: 128)",
    )
    parser.add_argument(
        "--sparsity_threshold",
        type=float,
        default=1e-2,
        help="Gate value below which a weight is considered pruned (default: 0.01)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Global random seed for reproducibility (default: 42)",
    )
    return parser.parse_args()


# =============================================================================
# SECTION B — Reproducibility
# =============================================================================

def set_reproducibility(seed: int) -> None:
    """Fix all random sources so that every run with the same seed is identical.

    PyTorch, NumPy, and Python's built-in `random` each maintain independent
    RNG state. All three must be seeded explicitly, otherwise a GPU kernel
    chosen by cuDNN may vary between runs and break determinism.
    """
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # covers multi-GPU setups
    np.random.seed(seed)
    random.seed(seed)
    # Force cuDNN to use only deterministic algorithms.
    # This may slightly reduce throughput on some hardware but guarantees
    # identical floating-point results across restarts.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False  # disables auto-tuning (non-deterministic)


# =============================================================================
# SECTION C — Device Handling
# =============================================================================

def get_device() -> torch.device:
    """Return the best available compute device and announce it."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Device] Using: {device}")
    return device


# =============================================================================
# SECTION D — PrunableLinear Layer
# =============================================================================

class PrunableLinear(nn.Module):
    """A drop-in replacement for nn.Linear that adds a per-weight learnable gate.

    Design rationale
    ----------------
    * **Sigmoid gates** — sigmoid is smooth and differentiable everywhere, and
      its output is bounded in (0, 1), making it a natural "soft switch".
      Raw, unbounded gate scores would make the L1 penalty behave differently
      at different magnitudes, complicating training dynamics.

    * **Continuous (not binary) gates** — binary {0, 1} gates have zero gradient
      almost everywhere (straight-through estimators exist but add complexity).
      Keeping gates in (0, 1) lets standard backprop flow gradients straight
      through the gate → weight product into the gate_scores parameter.

    * **Initialise gate_scores = 1** — sigmoid(1) ≈ 0.73, so the network starts
      with most connections partially open. Initialising to 0 (sigmoid = 0.5)
      or a large negative (sigmoid ≈ 0) would silence too many paths before
      training even begins, causing gradient starvation.

    Parameters
    ----------
    in_features  : int — dimensionality of each input sample
    out_features : int — dimensionality of each output sample
    """

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()

        # --- Weights (same initialisation as nn.Linear) ---
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.kaiming_uniform_(self.weight, a=np.sqrt(5))

        # --- Bias (zero-initialised, same as nn.Linear default) ---
        self.bias = nn.Parameter(torch.zeros(out_features))

        # --- Gate scores (initialised to 1 → sigmoid ≈ 0.73, "warm start") ---
        # Shape matches weight so every individual connection has its own gate.
        self.gate_scores = nn.Parameter(torch.ones(out_features, in_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute gated linear transformation.

        Step-by-step:
          1. Map gate_scores → (0, 1) via sigmoid (differentiable soft gate).
          2. Element-wise multiply: each weight is scaled by its gate.
          3. Standard affine transform using the pruned weight matrix.

        Using F.linear instead of nn.Linear is mandatory here because we need
        to pass a *computed* weight tensor (pruned_weights), not a stored
        nn.Linear parameter — nn.Linear would ignore our gated weights.
        """
        # Step 1: Convert raw scores to probabilities/gates
        gates = torch.sigmoid(self.gate_scores)

        # Step 2: Silence weights whose gate is near 0
        pruned_weights = self.weight * gates  # element-wise product

        # Step 3: Apply the gated linear map
        return F.linear(x, pruned_weights, self.bias)


# =============================================================================
# SECTION D (cont.) — Gradient Sanity Check
# =============================================================================

def verify_gradient_flow(
    model: nn.Module,
    sample_input: torch.Tensor,
    sample_target: torch.Tensor,
    criterion: nn.Module,
) -> None:
    """Assert that gradients reach both weight and gate_scores in the first layer.

    Called once before the main training loop so any gradient-blocking bug
    (e.g., a detach() or in-place op that breaks the autograd graph) is caught
    immediately rather than silently producing a model that never actually prunes.

    Parameters
    ----------
    model         : the SelfPruningNet instance
    sample_input  : a single batch pulled from the DataLoader
    sample_target : corresponding labels
    criterion     : loss function (CrossEntropyLoss)
    """
    model.train()
    model.zero_grad()

    output = model(sample_input)
    loss = criterion(output, sample_target)
    loss.backward()

    # These assertions will raise AssertionError if the autograd graph is broken.
    assert model.layers[0].weight.grad is not None, \
        "FATAL: No gradient on layers[0].weight — check the forward pass!"
    assert model.layers[0].gate_scores.grad is not None, \
        "FATAL: No gradient on layers[0].gate_scores — check the gate computation!"

    print("[Sanity Check] Gradient flow verified for weight and gate_scores ✓")
    model.zero_grad()  # clear grads so the real training starts fresh


# =============================================================================
# SECTION E — Neural Network
# =============================================================================

class SelfPruningNet(nn.Module):
    """Fully-connected network on CIFAR-10 using only PrunableLinear layers.

    Architecture
    ------------
    Input (flattened): 3 × 32 × 32 = 3072
    Layer 1: PrunableLinear(3072 → 1024) + ReLU
    Layer 2: PrunableLinear(1024 → 512)  + ReLU
    Layer 3: PrunableLinear(512  → 256)  + ReLU
    Output:  PrunableLinear(256  → 10)   (raw logits, no activation)

    Storing layers in nn.ModuleList (wrapped in nn.Sequential) keeps them
    accessible by index (e.g., model.layers[0]) — needed for the gradient
    sanity check and for iterating over PrunableLinear instances during
    sparsity computation.
    """

    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            PrunableLinear(3072, 1024),
            nn.ReLU(),
            PrunableLinear(1024, 512),
            nn.ReLU(),
            PrunableLinear(512, 256),
            nn.ReLU(),
            PrunableLinear(256, 10),
            # No final activation — CrossEntropyLoss expects raw logits.
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Flatten spatial dims then pass through gated layers."""
        x = x.view(x.size(0), -1)  # (B, 3, 32, 32) → (B, 3072)
        return self.layers(x)


# =============================================================================
# SECTION F — Sparsity Loss
# =============================================================================

def compute_sparsity_loss(model: nn.Module) -> torch.Tensor:
    """Compute the L1 regularisation term over all gate values.

    Mathematical intuition
    ----------------------
    * sigmoid(gate_scores) ∈ (0, 1) — all values are **strictly positive**.
    * Therefore sum(gates) == ‖gates‖₁  (L1 norm), since |x| = x when x > 0.
    * The gradient of the L1 norm w.r.t. a positive scalar x is simply +1 —
      a **constant** negative push toward zero applied uniformly regardless
      of the gate's current magnitude. This differs from L2 (gradient ∝ x),
      which weakens as weights shrink and never fully eliminates them.
    * Multiplying this loss by λ before adding to CrossEntropyLoss controls
      how aggressively the network is forced toward sparsity.

    Returns
    -------
    torch.Tensor (scalar) — differentiable; gradients flow back to gate_scores.
    """
    sparsity_loss = torch.tensor(0.0, device=next(model.parameters()).device)
    for module in model.modules():
        if isinstance(module, PrunableLinear):
            gates = torch.sigmoid(module.gate_scores)
            sparsity_loss = sparsity_loss + gates.sum()
    return sparsity_loss


# =============================================================================
# SECTION G — Data Loading
# =============================================================================

def get_data_loaders(batch_size: int):
    """Download CIFAR-10 and return (train_loader, test_loader).

    Normalization values are the dataset-wide per-channel mean and std,
    computed over the full 50 000-image training set. Using the correct
    statistics ensures the network sees zero-mean, unit-std inputs, which
    stabilises gradient magnitudes during early training.
    """
    # Standard CIFAR-10 channel mean and std
    mean = (0.4914, 0.4822, 0.4465)
    std  = (0.2470, 0.2435, 0.2616)

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    train_set = torchvision.datasets.CIFAR10(
        root="./data", train=True, download=True, transform=transform
    )
    test_set = torchvision.datasets.CIFAR10(
        root="./data", train=False, download=True, transform=transform
    )

    # num_workers=2 overlaps data I/O with GPU computation.
    # pin_memory=True speeds up host→device transfers on CUDA systems.
    train_loader = torch.utils.data.DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=True,
    )
    test_loader = torch.utils.data.DataLoader(
        test_set,
        batch_size=batch_size,
        shuffle=False,  # no need to shuffle evaluation data
        num_workers=2,
        pin_memory=True,
    )
    return train_loader, test_loader


# =============================================================================
# SECTION H — Training Loop
# =============================================================================

def train_one_run(
    model: nn.Module,
    train_loader,
    test_loader,
    lambda_val: float,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple:
    """Train the model for args.epochs epochs under a fixed λ.

    Parameters
    ----------
    model        : freshly-initialised SelfPruningNet (critical for fair comparison)
    train_loader : CIFAR-10 train DataLoader
    test_loader  : CIFAR-10 test DataLoader
    lambda_val   : sparsity regularisation coefficient
    args         : parsed CLI arguments (lr, epochs, sparsity_threshold)
    device       : torch.device (cuda or cpu)

    Returns
    -------
    (final_test_accuracy: float, sparsity_percentage: float)
    """
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    # Adam is a robust default for MLP classification; no need for a scheduler
    # at 25 epochs with this architecture.
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    for epoch in range(1, args.epochs + 1):
        # ---- Training phase ----
        model.train()
        running_loss = 0.0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            # Forward
            outputs = model(images)
            classification_loss = criterion(outputs, labels)

            # Add sparsity regularisation: λ × Σ sigmoid(gate_scores)
            sparsity_loss = compute_sparsity_loss(model)
            total_loss = classification_loss + lambda_val * sparsity_loss

            # Backward
            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()

            running_loss += total_loss.item()

        avg_loss = running_loss / len(train_loader)

        # ---- Evaluation phase ----
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()

        test_acc = 100.0 * correct / total
        print(
            f"  Epoch {epoch:2d}/{args.epochs} | "
            f"Loss: {avg_loss:.4f} | "
            f"Test Acc: {test_acc:.2f}%"
        )

    # ---- Compute final sparsity ----
    # Collect all gate values across every PrunableLinear layer.
    all_gates = []
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, PrunableLinear):
                gates = torch.sigmoid(module.gate_scores)
                all_gates.append(gates.flatten())

    all_gates_tensor = torch.cat(all_gates)
    # A gate is "pruned" if its value is below the threshold — effectively 0.
    sparsity_pct = (all_gates_tensor < args.sparsity_threshold).float().mean().item() * 100.0

    print(f"\n  [λ={lambda_val:.0e}] Final Test Accuracy: {test_acc:.2f}%")
    print(f"  [λ={lambda_val:.0e}] Sparsity Level: {sparsity_pct:.2f}% of gates pruned\n")

    return test_acc, sparsity_pct


# =============================================================================
# SECTION J — Visualization
# =============================================================================

def plot_gate_distribution(
    model: nn.Module,
    best_lambda: float,
    threshold: float,
    save_path: str = "gate_distribution.png",
) -> None:
    """Save a histogram of all gate values from the best-performing model.

    A healthy pruning result shows:
      * A sharp spike near 0 — weights that have been effectively silenced.
      * A secondary cluster away from 0 — connections the network kept active.

    Parameters
    ----------
    model       : trained SelfPruningNet (best λ run)
    best_lambda : the λ that achieved the best test accuracy (for the title)
    threshold   : gates below this value are counted as pruned (dashed line)
    save_path   : output file path
    """
    all_gates = []
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, PrunableLinear):
                gates = torch.sigmoid(module.gate_scores).detach().cpu().numpy()
                all_gates.append(gates.flatten())

    all_gates = np.concatenate(all_gates)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(all_gates, bins=50, range=(0, 1), color="steelblue", edgecolor="white", alpha=0.85)

    # Dashed red line at the pruning threshold
    ax.axvline(
        x=threshold,
        color="red",
        linestyle="--",
        linewidth=1.8,
        label=f"Threshold = {threshold}",
    )

    # Annotate the two regions
    y_max = ax.get_ylim()[1]
    ax.text(
        threshold - 0.005, y_max * 0.85,
        "Pruned",
        ha="right", va="top",
        color="red", fontsize=10, fontweight="bold",
    )
    ax.text(
        threshold + 0.005, y_max * 0.85,
        "Active",
        ha="left", va="top",
        color="steelblue", fontsize=10, fontweight="bold",
    )

    ax.set_title(
        f"Gate Value Distribution (λ = {best_lambda:.0e})\n"
        "Spike near 0 = pruned weights  |  Cluster away from 0 = active weights",
        fontsize=12,
    )
    ax.set_xlabel("Gate Value (sigmoid output)", fontsize=11)
    ax.set_ylabel("Count", fontsize=11)
    ax.legend(fontsize=10)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Visualization] Plot saved to {save_path}")


# =============================================================================
# SECTION I — Main Experiment Loop
# =============================================================================

def main() -> None:
    """Sweep λ values, collect results, print summary table, and generate plot."""
    args = parse_args()

    # --- Reproducibility & device ---
    set_reproducibility(args.seed)
    device = get_device()

    # --- Data (loaded once, shared across all λ runs) ---
    train_loader, test_loader = get_data_loaders(args.batch_size)

    results = []
    best_model = None
    best_lambda = None
    best_accuracy = -1.0

    for lambda_val in args.lambda_values:
        print("\n" + "=" * 55)
        print(f"Running experiment with λ = {lambda_val:.0e}")
        print("=" * 55)

        # --- Fresh model + fresh optimizer per λ run ---
        # Reusing the same model across runs would confound results: learned
        # gates from a previous λ would serve as a biased warm start.
        model = SelfPruningNet()

        # --- Gradient sanity check (runs once before the first epoch) ---
        # Pull a single batch just for the check; it is discarded afterwards.
        sample_images, sample_labels = next(iter(train_loader))
        sample_images = sample_images.to(device)
        sample_labels = sample_labels.to(device)
        criterion_check = nn.CrossEntropyLoss()
        verify_gradient_flow(model.to(device), sample_images, sample_labels, criterion_check)

        # --- Train ---
        accuracy, sparsity = train_one_run(
            model, train_loader, test_loader, lambda_val, args, device
        )
        results.append({"lambda": lambda_val, "accuracy": accuracy, "sparsity": sparsity})

        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_lambda = lambda_val
            best_model = model  # keep reference to best model for plotting

    # --- Summary table ---
    print("\n" + "=" * 55)
    print("SUMMARY TABLE")
    print("=" * 55)
    print(f"{'Lambda':<12} | {'Test Accuracy':>14} | {'Sparsity Level':>14}")
    print(f"{'-'*12}-+-{'-'*14}-+-{'-'*14}")
    for r in results:
        print(
            f"{r['lambda']:<12.0e} | {r['accuracy']:>13.2f}% | {r['sparsity']:>13.2f}%"
        )
    print("=" * 55)
    print(f"\nBest model: λ = {best_lambda:.0e} with Test Accuracy = {best_accuracy:.2f}%")

    # --- Gate distribution plot for the best model ---
    if best_model is not None:
        plot_gate_distribution(
            best_model,
            best_lambda=best_lambda,
            threshold=args.sparsity_threshold,
        )


if __name__ == "__main__":
    main()
