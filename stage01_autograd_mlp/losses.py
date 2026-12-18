"""
===============================================================================
STAGE 1 (PART C) — LOSS FUNCTIONS & NUMERICAL STABILITY
===============================================================================

GOAL:
Implement Mean Squared Error (MSE) and numerically stable Cross-Entropy loss
using your `Tensor` operations so gradients flow back automatically.

-------------------------------------------------------------------------------
STEP 1: MEAN SQUARED ERROR (`mse_loss`)
-------------------------------------------------------------------------------
Formula:
  MSE = (1 / N) * sum((preds - targets) ** 2)

Implementation notes:
  - Wrap `targets` in a `Tensor` if needed.
  - Compute `diff = preds - targets`, square it, sum all elements, and divide by `preds.data.size`.
  - Verify `loss.backward()` against numerical gradients!

-------------------------------------------------------------------------------
STEP 2: NUMERICALLY STABLE `cross_entropy_loss(logits, targets)`
-------------------------------------------------------------------------------
Given raw `logits` of shape `(B, C)` (batch size B, C classes) and integer class
indices `targets` of shape `(B,)`:

WHY NAIVE SOFTMAX FAILS:
If a logit is large (e.g. `1000.0`), `exp(1000.0)` overflows to `inf`, producing `NaN`!

THE LOG-SUM-EXP TRICK:
For each row, subtract the maximum logit `m = np.max(logits.data, axis=1, keepdims=True)`
(treating `m` as a constant without grad):
  1. `shifted = logits - Tensor(m, requires_grad=False)`
  2. `log_sum_exp = shifted.exp().sum(axis=1, keepdims=True).log()`
  3. `log_probs = shifted - log_sum_exp`
  4. Select the log-probability of the true class for each sample in the batch:
     - Build a one-hot mask `one_hot` of shape `(B, C)` where `one_hot[i, targets[i]] = 1.0`.
     - `nll = -(log_probs * Tensor(one_hot, requires_grad=False)).sum() * (1.0 / B)`
  5. Return `nll` (a scalar `Tensor`).

CHECK YOUR INTUITION:
At initialization with 10 balanced classes (random guessing), what should the initial
cross-entropy loss be? Roughly `-log(1/10) = ln(10) ≈ 2.3026`! If you see ~2.30 on step 0,
your forward loss is calibrated properly.
"""
