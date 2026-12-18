# Stage 1 — Neural Networks & Autograd Engine *(Weeks 1–2)*

**Objective:** Build a working **Reverse-Mode Autograd Engine & Multi-Layer Perceptron (MLP)** completely from scratch in Python + NumPy (**zero PyTorch**), and train it to classify handwritten digits (MNIST).

---

## 1. Core Concepts & Mathematics

1. **Perceptrons & Forward Pass**
   - Linear layer: $z = XW + b$
   - Batch shapes: $X \in \mathbb{R}^{B \times D_{\text{in}}}$, $W \in \mathbb{R}^{D_{\text{in}} \times D_{\text{out}}}$, $b \in \mathbb{R}^{1 \times D_{\text{out}}}$

2. **Activation Functions**
   - `Sigmoid`, `Tanh`, `ReLU`, `Leaky ReLU`, and `Softmax`
   - Why non-linearity is required (without it, stacked linear layers collapse into a single linear transformation)
   - Numerical stability in Softmax via the **log-sum-exp** trick: subtract $\max(z)$ before $\exp$

3. **Loss Functions**
   - **MSE:** $\frac{1}{N} \sum (\hat{y} - y)^2$
   - **Binary Cross-Entropy (BCE)** & **Categorical Cross-Entropy**

4. **Computational Graphs & Backpropagation**
   - Build a Directed Acyclic Graph (DAG) during the forward pass
   - Topological sort from inputs to scalar loss
   - Reverse-mode autodiff: apply local derivatives and the Chain Rule in reverse topological order
   - Always **accumulate** gradients (`+=`), never overwrite, because a node can feed multiple downstream branches

5. **Initialization & Gradient Checking**
   - Xavier/Glorot & He/Kaiming initialization to keep activation variance stable
   - **Finite-Difference Check:** Verify analytical gradients against $\frac{f(x + h) - f(x - h)}{2h}$ within `1e-6`

---

## 2. Shared Build Breakdown

- **Part A (`autograd.py`):** `Tensor` node storing `data`, `grad`, `_prev`, `_backward()`, topological sort, and ops (`+`, `-`, `*`, `/`, `@`, `sum`, `exp`, `log`, `tanh`, `relu`).
- **Part B (`nn.py`):** `Module` base class (`parameters()`, `zero_grad()`), `Linear`, and `MLP`.
- **Part C (`losses.py` & `tests/test_grad.py`):** Numerically stable `cross_entropy_loss` and automated gradient checks.
- **Part D (`train_mnist.py`):** Mini-batch SGD training loop, train/val split, accuracy tracking, and Matplotlib loss curves.

---

## 3. Essential Resources

- **3Blue1Brown — Neural Networks Playlist:** <https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi>
- **Andrej Karpathy — Building micrograd:** <https://www.youtube.com/watch?v=VMj-3S1tku0>
- **NumPy Docs:** <https://numpy.org/doc/>
- **Stanford CS231n Notes:** <https://cs231n.stanford.edu/>
- **Dive into Deep Learning (Ch. 3–5):** <https://d2l.ai/>
- **Deep Learning (Goodfellow et al., Ch. 6):** <https://www.deeplearningbook.org/>

---

## 4. Stage 1 Completion Gate

- [ ] Explain why non-linear activations are essential and how Softmax + Cross-Entropy combine.
- [ ] Trace backpropagation by hand through a 2-layer MLP.
- [ ] Pass all numerical gradient checks (`< 1e-6` error).
- [ ] Train the NumPy MLP on MNIST and plot train vs. validation loss/accuracy.
