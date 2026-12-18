# Stage 2 — Optimizers, Diagnostics & PyTorch Engineering *(Weeks 3–4)*

**Objective:** Transition from our NumPy engine to **PyTorch**, mastering modern optimization, normalization, regularization, and training diagnostics.

## Core Topics
- **Optimizers:** Batch GD, SGD, Mini-batch GD, Momentum, RMSProp, Adam, AdamW (decoupled weight decay), LR scheduling, gradient clipping.
- **Regularization & Normalization:** Dropout, Weight Decay, Batch Normalization, Layer Normalization, Early Stopping.
- **PyTorch Engineering:** `torch.Tensor`, `autograd`, `nn.Module`, `torch.optim`, `Dataset` & `DataLoader`, `state_dict` checkpointing, reproducibility (fixed seeds).

## Completion Gate
- [ ] Build a modular, reproducible PyTorch training & validation pipeline.
- [ ] Diagnose overfitting, underfitting, and unstable training from loss/gradient curves.
