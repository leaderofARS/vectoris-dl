# Prerequisites & Environment Setup

## 1. Environment Setup

Create an isolated Python environment (`Python 3.10+`):

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate
```

Install the core scientific stack for Stage 1:

```bash
pip install numpy matplotlib pytest
```

*(PyTorch will be added in Stage 2 once our NumPy Autograd Engine is complete.)*

---

## 2. Core Math & Python Checklist (Before Stage 1)

- **Python:** Functions, classes, magic methods (`__add__`, `__mul__`, `__matmul__`), type hints.
- **NumPy:** `ndarray` shapes, broadcasting rules, matrix multiplication (`@`), `np.sum(..., axis=..., keepdims=True)`.
- **Calculus:** Partial derivatives and the multivariable Chain Rule.
- **Numerical Stability:** Why `exp(x)` overflows and how the log-sum-exp trick prevents it.
