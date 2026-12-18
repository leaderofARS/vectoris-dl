"""
===============================================================================
STAGE 1 (PART A) — REVERSE-MODE AUTOGRAD ENGINE (NUMPY)
===============================================================================

GOAL:
Build a `Tensor` class that wraps a NumPy array and automatically computes
gradients via reverse-mode automatic differentiation (`backward()`).

-------------------------------------------------------------------------------
STEP 1: UNDERSTAND THE `Tensor` DATA STRUCTURE
-------------------------------------------------------------------------------
Each `Tensor` node in your computational graph should store:
  1. `self.data`  -> np.ndarray (cast to float64 for numerical precision)
  2. `self.grad`  -> np.ndarray of the exact same shape as `self.data`, initialized to 0s
  3. `self._prev` -> set of parent `Tensor` objects that created this node
  4. `self._op`   -> string label of the operation (e.g. '+', '*', '@', 'relu') for debugging
  5. `self._backward` -> a zero-argument function/closure that propagates `self.grad`
                         back into each parent's `.grad` using the Chain Rule.

TIP:
Whenever an operation receives a plain Python float/int or NumPy array (e.g. `x + 2.0`),
wrap it in `Tensor(other)` if it isn't already a `Tensor`.

-------------------------------------------------------------------------------
STEP 2: IMPLEMENT `backward()` (TOPOLOGICAL SORT + REVERSE PASS)
-------------------------------------------------------------------------------
When `loss.backward()` is called on a scalar loss Tensor:
  1. Build a topological ordering of all nodes reachable from `self` via DFS:
       - Visit each child in `node._prev` recursively before appending `node` to `topo`.
       - Track visited nodes using `id(node)` in a `visited` set.
  2. Seed the gradient at the output node:
       - `self.grad = np.ones_like(self.data, dtype=np.float64)`
  3. Iterate `for node in reversed(topo): node._backward()`

CRITICAL RULE:
Inside every `_backward()`, ALWAYS accumulate gradients with `+=` (never `=`)!
Why? Because if a single Tensor `x` is used twice (e.g. `y = x + x` or `z = x * x`),
the multivariate Chain Rule says its total gradient is the SUM of gradients from all paths.

-------------------------------------------------------------------------------
STEP 3: HANDLE NUMPY BROADCASTING IN `_backward()`
-------------------------------------------------------------------------------
When adding a bias `(1, out_features)` to `(batch_size, out_features)`, NumPy
broadcasts `(1, out_features)` across the batch dimension during the forward pass.
During the backward pass, `out.grad` has shape `(batch_size, out_features)`, which
is LARGER than `b.data.shape == (1, out_features)`!

Write a helper `_unbroadcast(grad, target_shape)`:
  - While `grad.ndim > len(target_shape)`: sum over `axis=0`.
  - For each axis `i` where `target_shape[i] == 1` and `grad.shape[i] > 1`:
    sum over `axis=i` with `keepdims=True`.
  - Return the reduced gradient matching `target_shape`.

-------------------------------------------------------------------------------
STEP 4: IMPLEMENT CORE OPERATIONS & THEIR LOCAL GRADIENTS
-------------------------------------------------------------------------------
For each op, compute `out = Tensor(...)`, define `def _backward():`, attach it to
`out._backward = _backward`, and return `out`:

  1. Addition (`__add__`, `out = a + b`):
     - `a.grad += _unbroadcast(out.grad, a.data.shape)`
     - `b.grad += _unbroadcast(out.grad, b.data.shape)`

  2. Multiplication (`__mul__`, `out = a * b`):
     - `a.grad += _unbroadcast(b.data * out.grad, a.data.shape)`
     - `b.grad += _unbroadcast(a.data * out.grad, b.data.shape)`

  3. Negation / Subtraction (`__neg__`, `__sub__`, `__radd__`, `__rmul__`, `__rsub__`):
     - Can be built cleanly on top of `__add__` and `__mul__` (e.g. `a - b = a + (-1.0 * b)`).

  4. Matrix Multiplication (`__matmul__`, `out = A @ B`):
     - Forward: `A` is `(M, K)`, `B` is `(K, N)` -> `out` is `(M, N)`
     - Backward:
         `A.grad += out.grad @ B.data.T`
         `B.grad += A.data.T @ out.grad`
     - Verify shapes! `(M, N) @ (N, K) -> (M, K)` and `(K, M) @ (M, N) -> (K, N)`.

  5. Summation (`sum(axis=..., keepdims=...)`):
     - If `keepdims=False` and `axis` is not None, expand `out.grad` back with `np.expand_dims`
       before broadcasting it with `np.ones_like(a.data) * grad`.

  6. Elementwise Nonlinearities & Math:
     - `relu()`: Forward `np.maximum(0, x)`. Backward: `x.grad += (out.data > 0) * out.grad`.
     - `tanh()`: Forward `np.tanh(x)`. Backward: `x.grad += (1.0 - out.data ** 2) * out.grad`.
     - `exp()`:  Forward `np.exp(x)`. Backward: `x.grad += out.data * out.grad`.
     - `log()`:  Forward `np.log(x)`. Backward: `x.grad += (1.0 / x.data) * out.grad`.
     - Power (`__pow__(self, power)`): Forward `x ** p`. Backward: `x.grad += (p * x.data ** (p - 1)) * out.grad`.

-------------------------------------------------------------------------------
STEP 5: VERIFY EVERYTHING
-------------------------------------------------------------------------------
Once implemented, test every single op with `tests/test_grad.py` using central
finite differences before moving on to `nn.py`!
"""
