"""
===============================================================================
STAGE 1 (PART C) — NUMERICAL GRADIENT CHECKER & UNIT TESTS
===============================================================================

GOAL:
Never trust a manual backward pass until you verify it against central finite
differences!

-------------------------------------------------------------------------------
HOW NUMERICAL GRADIENT CHECKING WORKS
-------------------------------------------------------------------------------
For any scalar-valued function `f(x)`, the partial derivative with respect to
element `x[i]` is approximated by the central difference formula:

    df / dx[i] ≈ (f(x + eps * e_i) - f(x - eps * e_i)) / (2 * eps)

where `eps = 1e-6` and `e_i` is 1 at index `i` and 0 elsewhere.

-------------------------------------------------------------------------------
STEP-BY-STEP TEST PLAN
-------------------------------------------------------------------------------
1. Write `numerical_gradient(fn, x, eps=1e-6)`:
   - Iterate over every index `idx` of `x` (using `np.nditer` with `multi_index`).
   - Perturb `x[idx]` by `+eps` -> evaluate `fn(x)`.
   - Perturb `x[idx]` by `-eps` -> evaluate `fn(x)`.
   - Restore `x[idx]` to its original value.
   - Store `(fx_plus - fx_minus) / (2 * eps)`.

2. Test every `Tensor` op individually:
   - `test_add_and_broadcast()`: compare `(A + b).sum()` analytical vs. numerical grads.
   - `test_mul()`: compare `(A * B).sum()` analytical vs. numerical grads.
   - `test_matmul()`: compare `(A @ B).sum()` analytical vs. numerical grads.
   - `test_relu_and_tanh()`: avoid exact `0.0` inputs for ReLU (non-differentiable kink).
   - `test_cross_entropy_loss()`: check `logits.grad` with `np.testing.assert_allclose(..., rtol=1e-5, atol=1e-5)`.

Run all tests with:
    pytest -v
"""
