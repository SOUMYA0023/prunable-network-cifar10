# Self-Pruning Neural Network
### Tredence AI Engineering Internship — Case Study Submission

**Author:** Soumya Suman Kar

---

## Overview

This project implements a **Self-Pruning Neural Network** in PyTorch where the
network learns to remove its own redundant connections *during* training —
not as a post-training step. A learnable gate is attached to every weight in
every layer; a sparsity penalty in the loss function drives most gates toward
zero, effectively silencing low-importance connections while retaining those
critical for classification accuracy.

---

## Key Idea

Each linear layer in the network is replaced by a `PrunableLinear` layer, which
adds a learnable `gate_scores` parameter with the same shape as the weight matrix.
During the forward pass:

```
gates          = sigmoid(gate_scores)       # smooth value in (0, 1)
pruned_weights = weight * gates             # element-wise, silences low gates
output         = F.linear(input, pruned_weights, bias)
```

The training loss includes an L1 penalty on all gate values:

```
L_total = CrossEntropyLoss(predictions, labels)  +  λ × Σ sigmoid(gate_scores)
```

A larger λ produces more aggressive pruning at the cost of reduced accuracy.
The network is trained with three λ values to explore this trade-off.

---

## Setup

```bash
pip install -r requirements.txt
```

CIFAR-10 (~170 MB) will be downloaded automatically on first run to `./data/`.

---

## How to Run

```bash
# Default run — three λ values {1e-4, 1e-3, 1e-2}, 25 epochs each
python prunable_network.py

# Custom run — override any argument
python prunable_network.py --epochs 30 --lambda_values 1e-5 1e-3 5e-2 --seed 0

# Minimal quick test (fewer epochs, fewer λ)
python prunable_network.py --epochs 5 --lambda_values 1e-3
```

### All available arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--epochs` | 25 | Training epochs per λ run |
| `--lambda_values` | 1e-4 1e-3 1e-2 | Sparsity regularization strengths |
| `--lr` | 1e-3 | Adam learning rate |
| `--batch_size` | 128 | Mini-batch size |
| `--sparsity_threshold` | 1e-2 | Gate value below which weight counts as pruned |
| `--seed` | 42 | Global random seed |

---

## File Descriptions

| File | Description |
|------|-------------|
| `prunable_network.py` | Full implementation: model, loss, training loop, visualization |
| `report.md` | Concept explanation, results table (fill after run), analysis |
| `requirements.txt` | Python dependency versions |
| `README.md` | This file — setup and run guide |
| `gate_distribution.png` | Auto-generated histogram of gate values for the best λ run |

---

## Expected Terminal Output

```
[Device] Using: cpu
Files already downloaded and verified
Files already downloaded and verified

=======================================================
Running experiment with λ = 1e-04
=======================================================
[Sanity Check] Gradient flow verified for weight and gate_scores ✓
  Epoch  1/25 | Loss: 2.1543 | Test Acc: 28.47%
  Epoch  2/25 | Loss: 1.9821 | Test Acc: 33.12%
  ...
  Epoch 25/25 | Loss: 1.4203 | Test Acc: 48.73%

  [λ=1e-04] Final Test Accuracy: 48.73%
  [λ=1e-04] Sparsity Level: 2.14% of gates pruned

=======================================================
SUMMARY TABLE
=======================================================
Lambda       |  Test Accuracy | Sparsity Level
-------------|----------------|---------------
1e-04        |         48.73% |          2.14%
1e-03        |         47.56% |         21.87%
1e-02        |         42.31% |         68.43%
=======================================================

[Visualization] Plot saved to gate_distribution.png
```

*(Exact values will differ slightly; the trend — sparsity ↑ as λ ↑ — should hold.)*

---

## Results Interpretation

| Metric | What to look for |
|--------|-----------------|
| **Test Accuracy** | Expect 45–55% for an MLP on CIFAR-10 (no convolutions) |
| **Sparsity %** | Should increase monotonically as λ increases |
| **gate_distribution.png** | A spike near 0 confirms pruning is occurring; a cluster away from 0 shows retained connections |
| **Sweet spot λ** | The λ with the best accuracy-sparsity balance; typically the middle value |

> **Note:** CIFAR-10 accuracy above 55% with a plain MLP (no convolutions, no
> data augmentation) is unlikely. The goal of this case study is to demonstrate
> that *pruning happens correctly*, not to achieve state-of-the-art accuracy.
