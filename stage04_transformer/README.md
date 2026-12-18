# Stage 4 — Attention & Transformer Architecture *(Weeks 7–8+)*

**Primary Paper:** *Attention Is All You Need* (Vaswani et al., 2017) — <https://arxiv.org/abs/1706.03762>

**Objective:** Bridge sequence models to modern LLMs by implementing Attention and a complete Transformer from scratch in PyTorch.

## Core Topics
- **Attention:** RNN context-vector bottleneck, Bahdanau & Luong attention, Query/Key/Value, **Scaled Dot-Product Attention** ($\text{softmax}(QK^T / \sqrt{d_k} + M)V$), causal & padding masks, **Multi-Head Attention**.
- **Transformers:** Sinusoidal & learned positional encodings, **RoPE**, Pre-LN vs. Post-LN, residual connections, feed-forward blocks, Encoder & Decoder stacks, teacher forcing, autoregressive generation.

## Completion Gate
- [ ] Implement Scaled Dot-Product & Multi-Head Attention in NumPy and verify against PyTorch.
- [ ] Implement and train a complete PyTorch Transformer from scratch without `nn.Transformer`.
