"""Verify checkpoint checksums and strict compatibility with the model code."""

import hashlib

import torch

from model import build_model
from model_registry import MODEL_CONFIGS


for model_name, config in MODEL_CONFIGS.items():
    checkpoint_path = config["checkpoint"]
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Missing {checkpoint_path}. Run `git lfs pull` if needed.")

    digest = hashlib.sha256()
    with checkpoint_path.open("rb") as checkpoint_file:
        for chunk in iter(lambda: checkpoint_file.read(1024 * 1024), b""):
            digest.update(chunk)
    actual_sha256 = digest.hexdigest()
    if actual_sha256 != config["sha256"]:
        raise RuntimeError(
            f"SHA-256 mismatch for {checkpoint_path.name}: "
            f"expected {config['sha256']}, got {actual_sha256}"
        )

    state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = build_model(len(config["class_names"]))
    model.load_state_dict(state_dict, strict=True)
    print(f"OK  {model_name:22s} {actual_sha256}")

print("All six released main-analysis checkpoints passed verification.")
