# Contributing to vectoris-dl

Welcome to **Vectoris Lab**. Follow this workflow to keep our shared repository clean, educational, and easy to review.

## Branch & PR Workflow

1. **Pull latest `main`:**
   ```bash
   git checkout main && git pull origin main
   ```
2. **Create a feature branch:**
   ```bash
   git checkout -b feat/stage1-part-a-autograd
   ```
3. **Document your code:**
   - Include clear docstrings explaining *what* a module does and *why* (including tensor shapes and equations where helpful).
   - Add comments on non-obvious math (e.g., broadcasting gradient reductions, log-sum-exp stability).
4. **Test before pushing:**
   - Verify analytical gradients against finite-difference numerical gradients (`< 1e-6` error).
5. **Open a Pull Request:**
   - Summarize what you implemented, how you tested it, and any AI assistance used.
   - Share the PR link in `#projects-and-code-reviews` for peer review.

## Code Review Standards

- **Correctness & Math Fidelity:** Equations match the implementation.
- **No Black-Box Shortcuts:** Core mechanisms in Stage 1 must use pure Python + NumPy (no PyTorch).
- **Readability:** Clear variable names, type hints, and concise comments.
