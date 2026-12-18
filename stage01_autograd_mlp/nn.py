"""
===============================================================================
STAGE 1 (PART B) — NEURAL NETWORK MODULES (Module, Linear, MLP)
===============================================================================

GOAL:
Build clean, PyTorch-inspired neural network building blocks on top of your
NumPy `Tensor` autograd engine.

-------------------------------------------------------------------------------
STEP 1: `Module` BASE CLASS
-------------------------------------------------------------------------------
Create a `Module` base class with two methods:
  1. `parameters(self) -> list[Tensor]`: returns `[]` by default.
  2. `zero_grad(self) -> None`: loops over `self.parameters()` and zeroes `.grad`.

-------------------------------------------------------------------------------
STEP 2: `Linear` LAYER (`y = x @ W + b`)
-------------------------------------------------------------------------------
Subclass `Module`:
  1. `__init__(self, in_features: int, out_features: int, init: str = "he")`:
     - Initialize weight matrix `W` of shape `(in_features, out_features)`:
         * He/Kaiming init (for ReLU): `np.random.randn(in, out) * np.sqrt(2.0 / in)`
         * Xavier/Glorot init (for Tanh/Sigmoid): `np.random.randn(in, out) * np.sqrt(1.0 / in)`
       Why? Keeping activation variance ~1.0 across layers prevents vanishing/exploding signals!
     - Initialize bias `b` of shape `(1, out_features)` as zeros: `Tensor(np.zeros((1, out_features)))`.
  2. `__call__(self, x: Tensor) -> Tensor`:
     - Return `x @ self.W + self.b`.
  3. `parameters(self) -> list[Tensor]`:
     - Return `[self.W, self.b]`.

-------------------------------------------------------------------------------
STEP 3: `MLP` (MULTI-LAYER PERCEPTRON)
-------------------------------------------------------------------------------
Subclass `Module`:
  1. `__init__(self, layer_sizes: list[int])`:
     - Given e.g. `[784, 128, 64, 10]`, create a list of `Linear(layer_sizes[i], layer_sizes[i+1])`.
  2. `__call__(self, x: Tensor) -> Tensor`:
     - Pass `x` through each hidden `Linear` layer followed by `.relu()` (or `.tanh()`).
     - IMPORTANT: Do NOT apply ReLU after the final output layer! Return raw logits
       so your loss function (Cross-Entropy) can apply Softmax safely.
  3. `parameters(self) -> list[Tensor]`:
     - Collect and return all `W` and `b` Tensors from every `Linear` layer.
"""
