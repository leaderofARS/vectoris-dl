"""
===============================================================================
STAGE 1 (PART D) — TRAINING LOOP, MNIST CLASSIFICATION & DIAGNOSTICS
===============================================================================

GOAL:
Train your NumPy `MLP` on MNIST handwritten digits (zero PyTorch!) and plot
training vs. validation loss & accuracy.

-------------------------------------------------------------------------------
STEP 1: LOAD & PREPROCESS MNIST
-------------------------------------------------------------------------------
  1. Load MNIST (e.g. via `sklearn.datasets.fetch_openml('mnist_784')` or `mnist.npz`).
  2. Normalize pixel values from `[0, 255]` to `[0.0, 1.0]` by dividing by `255.0`.
  3. Split into Train / Validation / Test sets (NEVER leak validation/test into training!).
  4. Verify shapes: `X_train` is `(N, 784)`, `y_train` is `(N,)` integer labels `0..9`.

-------------------------------------------------------------------------------
STEP 2: INITIALIZE MODEL & HYPERPARAMETERS
-------------------------------------------------------------------------------
  - Fix random seed (`np.random.seed(42)`) for reproducibility.
  - Architecture: `MLP([784, 128, 64, 10])`
  - Learning rate: start around `lr = 0.05` or `0.1` for mini-batch SGD.
  - Batch size: `64` or `128`, Epochs: `10–20`.

-------------------------------------------------------------------------------
STEP 3: MINI-BATCH SGD TRAINING LOOP
-------------------------------------------------------------------------------
For each epoch:
  1. Shuffle training indices: `perm = np.random.permutation(len(X_train))`
  2. Slice batches `(X_batch, y_batch)` of size `batch_size`.
  3. Forward pass: `logits = model(Tensor(X_batch))`
  4. Compute loss: `loss = cross_entropy_loss(logits, y_batch)`
  5. Zero old gradients: `model.zero_grad()`
  6. Backward pass: `loss.backward()`
  7. SGD parameter update:
       `for p in model.parameters(): p.data -= lr * p.grad`
  8. Track training loss & accuracy per epoch.
  9. Evaluate on Validation set (no `backward()` needed!) at the end of every epoch.

-------------------------------------------------------------------------------
STEP 4: DIAGNOSTICS & VISUALIZATION (MATPLOTLIB)
-------------------------------------------------------------------------------
Plot two side-by-side subplots:
  - Left: Train Loss vs. Validation Loss over epochs.
  - Right: Train Accuracy vs. Validation Accuracy over epochs.

Sanity checks:
  - Initial loss should start near `ln(10) ≈ 2.30`.
  - Expect >95% validation accuracy with a 2-hidden-layer MLP on MNIST!
"""
