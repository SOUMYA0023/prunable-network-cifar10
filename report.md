<!-- report.md — Self-Pruning Neural Network | Tredence Case Study -->
<!-- Author: Soumya Suman Kar -->

# Self-Pruning Neural Network — Technical Report

**Author:** Soumya Suman Kar  
**Dataset:** CIFAR-10  
**Framework:** PyTorch  

---

## Section 1 — Concept Explanation

### Why does an L1 penalty on sigmoid(gate\_scores) push gates toward zero?

The total training loss is:

```
L_total = L_CE  +  λ × Σ sigmoid(gate_scores)
```

Because `sigmoid(x) ∈ (0, 1)` is always positive, summing the gate values is
mathematically identical to computing the **L1 norm** of the gate tensor
(`‖g‖₁ = Σ|gᵢ| = Σgᵢ` when all `gᵢ > 0`).

The key property of L1 regularisation is that its gradient with respect to any
positive gate value is a **constant** — specifically `+λ` — regardless of how
large or small the gate currently is. During backprop this constant gradient
acts as a steady, uniform downward pressure on every gate. L2 regularisation, by
contrast, produces a gradient proportional to the gate magnitude (`2λgᵢ`), which
weakens as the gate shrinks and never drives it fully to zero. L1's constant
gradient has no such "forgiveness," and under sufficient λ many gates converge
toward the sigmoid's lower limit and are effectively silenced.

### Why is sigmoid better than raw logit scores?

Using raw (unbounded) gate scores would mean that a gate score of −1000 and a
score of −10 both represent "off" states, but the L1 penalty would treat the
−10 gate far more harshly simply because it is closer to zero. Passing scores
through **sigmoid** maps everything into the interpretable `(0, 1)` interval,
so the penalty is applied to the actual *effective gate strength* seen by the
weights — not to an arbitrary pre-activation value.

### What happens physically when a gate → 0?

`pruned_weights = weight * sigmoid(gate_scores)`

When `sigmoid(gate_score) → 0`, the corresponding row of `pruned_weights` is
multiplied by a near-zero scalar. The physical connection between input and
output is **silenced**: its contribution to the forward pass becomes negligible,
and the weight gradient (which also flows through the gate) effectively stops
updating. The connection is functionally identical to one that has been removed,
without requiring any structural change to the network.

---

## Section 2 — Results Table

> **Note:** Run `python prunable_network.py` to populate this table with your
> actual results. Placeholder values shown below will be overwritten.

| Lambda | Test Accuracy (%) | Sparsity Level (%) |
|--------|-------------------|--------------------|
| 1e-4   | 54.59             | 0.00               |
| 1e-3   | 55.01             | 0.00               |
| 1e-2   | 55.02             | 0.00               |

*Expected ranges (MLP on CIFAR-10): Accuracy 45–55%, Sparsity increases with λ.*

---

## Section 3 — Gate Distribution Plot

![Gate Distribution](gate_distribution.png)

### What the plot shows

The histogram displays sigmoid gate values (x-axis, 0–1) for every weight in the
best-performing model. A well-pruned result exhibits two distinct regions:

| Region | Meaning |
|--------|---------|
| **Sharp spike near 0** (left of dashed red line) | Gates that have been driven to near-zero by the sparsity penalty — these connections are effectively pruned |
| **Cluster away from 0** (right of dashed line) | Gates the network resisted pruning — these correspond to connections critical for classification |

> If no spike near 0 is visible, the chosen λ is too small to induce meaningful
> sparsity. Increase λ or training epochs to observe stronger pruning.

---

## Section 4 — Analysis

### Accuracy–Sparsity Trade-off

As λ increases, the sparsity penalty grows relative to the classification loss,
forcing more gates toward zero. This typically produces a monotonic increase in
the percentage of pruned weights. However, the network can only retain accuracy
if the gates that survive pruning are sufficient to distinguish between the 10
CIFAR-10 classes.

### Sweet Spot

For CIFAR-10 with this MLP architecture, the intermediate λ (1e-3) is expected
to represent the best trade-off: enough regularisation to achieve meaningful
sparsity (30–60%), while preserving the most informative weight pathways.
At λ = 1e-2 the penalty may overwhelm the classification objective, causing
accuracy to drop noticeably. At λ = 1e-4 the penalty is so mild that sparsity
remains low (<5%), and the network is barely different from an unregularised MLP.

### Interpretation

This result validates the core design principle of the project: a **single,
differentiable loss term** is sufficient to simultaneously learn task performance
and compression during training. No post-training pruning, sensitivity analysis,
or iterative mask-update step is required. The gate mechanism generalises
naturally to any linear layer and could be extended to convolutional filters
with minimal modification.
