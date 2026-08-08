# Model weights

This directory contains the six final models used in the main 2025 mouse-kidney analysis. It does **not** contain the 30 checkpoints produced by the later five-fold cross-validation experiment.

The `.pth` files are bare PyTorch `state_dict` objects and are tracked with Git LFS. Their byte sizes, SHA-256 checksums, expected image scales, and class orders are recorded in `model_manifest.json`.

After cloning, retrieve the weights with:

```bash
git lfs pull
python verify_models.py
```
