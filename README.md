# vectoris-dl

**Vectoris Lab** — *Engineering Knowledge Through Practice.*

A shared, first-principles Deep Learning & Modern AI learning repository. Instead of treating frameworks as black boxes, we understand the mathematics, implement core architectures manually from scratch, test them rigorously, and review each other's code.

---

## Learning Philosophy

1. **First Principles First:** Understand the math and implement core mechanisms manually (starting in NumPy) before relying on high-level abstractions.
2. **Project-First Collaboration:** Every stage is anchored around a concrete, shared build where each member owns a component.
3. **Verification & Diagnostics:** Every implementation must be backed by numerical gradient checks, unit tests, and loss/accuracy diagnostics.
4. **AI-Assistance Transparency:** AI tools are welcome for clarification and debugging, but every contributor must understand and explain every line they submit.

---

## Curriculum Roadmap

| Stage | Focus | Core Concepts & Build | Guide |
|---|---|---|---|
| **Stage 1** | Neural Networks & Autograd | Reverse-mode autograd in NumPy, activations, losses, MLP on MNIST | [stage01_autograd_mlp](stage01_autograd_mlp/README.md) |
| **Stage 2** | Optimizers & PyTorch | SGD, Momentum, AdamW, BatchNorm/LayerNorm, `nn.Module`, `DataLoader` | [stage02_pytorch_pipeline](stage02_pytorch_pipeline/README.md) |
| **Stage 3** | Vision & Sequence Models | `Conv2D`, ResNet, RNN, BPTT, LSTM, VAE, Basic GAN | [stage03_vision_sequence](stage03_vision_sequence/README.md) |
| **Stage 4** | Attention & Transformers | Scaled Dot-Product Attention, Multi-Head Attention, RoPE, Full Transformer | [stage04_transformer](stage04_transformer/README.md) |

---

## Quick Start

See [docs/00_prerequisites_and_setup.md](docs/00_prerequisites_and_setup.md) for environment setup and [CONTRIBUTING.md](CONTRIBUTING.md) for branch/PR guidelines.
