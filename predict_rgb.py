"""Minimal inference example for one RGB pathology image."""

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import zoom

from model import load_model
from model_registry import MODEL_CONFIGS


# -----------------------------------------------------------------------------
# Configuration: edit these values, then run `python predict_rgb.py`.
# -----------------------------------------------------------------------------
MODEL_NAME = "he_components"
INPUT_IMAGE = Path("example_rgb.png")
OUTPUT_DIR = Path("outputs")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
OVERLAY_ALPHA = 0.45


def preprocess_rgb(image_rgb):
    """Match the original uint8 RGB -> ImageNet-normalized tensor conversion."""
    image_tensor = image_rgb.astype(np.float64) / 255.0
    mean = np.asarray([0.485, 0.456, 0.406], dtype=np.float64)
    std = np.asarray([0.229, 0.224, 0.225], dtype=np.float64)
    image_tensor = (image_tensor - mean) / std
    image_tensor = image_tensor.transpose(2, 0, 1).copy()
    return torch.from_numpy(image_tensor).float().unsqueeze(0)


def pad_to_multiple_of_16(image_rgb):
    height, width = image_rgb.shape[:2]
    padded_height = ((height + 15) // 16) * 16
    padded_width = ((width + 15) // 16) * 16
    padded = np.full((padded_height, padded_width, 3), 255, dtype=np.uint8)
    padded[:height, :width] = image_rgb
    return padded


def run_inference(model_name, input_image, output_dir, device, overlay_alpha=0.45):
    input_image = Path(input_image)
    output_dir = Path(output_dir)

    if model_name not in MODEL_CONFIGS:
        choices = ", ".join(MODEL_CONFIGS)
        raise ValueError(f"Unknown model_name {model_name!r}. Choose one of: {choices}")
    if not input_image.is_file():
        raise FileNotFoundError(
            f"Input image not found: {input_image}\n"
            "Set INPUT_IMAGE near the top of predict_rgb.py to a PNG/JPEG/TIFF RGB image."
        )
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"device={device!r}, but CUDA is unavailable")
    if not 0.0 <= overlay_alpha <= 1.0:
        raise ValueError(f"overlay_alpha must be in [0, 1], got {overlay_alpha}")

    config = MODEL_CONFIGS[model_name]
    class_names = config["class_names"]
    model = load_model(config["checkpoint"], len(class_names), device)

    image = Image.open(input_image).convert("RGB")
    image_rgb = np.asarray(image, dtype=np.uint8)
    height, width = image_rgb.shape[:2]
    padded_rgb = pad_to_multiple_of_16(image_rgb)
    model_input = preprocess_rgb(padded_rgb).to(device)

    with torch.inference_mode():
        probabilities = model(model_input)[0].cpu().numpy()

    # The network output is half-resolution. Bilinear interpolation matches the
    # original inference path before argmax and one-based label conversion.
    probabilities = zoom(probabilities, (1, 2, 2), order=1, mode="nearest")
    if probabilities.shape[1:] != padded_rgb.shape[:2]:
        raise RuntimeError(
            f"Unexpected output shape {probabilities.shape[1:]} for input {padded_rgb.shape[:2]}"
        )
    probabilities = probabilities[:, :height, :width]
    label_mask = probabilities.argmax(axis=0).astype(np.uint8) + 1

    palette = np.zeros((len(class_names) + 1, 3), dtype=np.uint8)
    palette[1:] = np.asarray(config["colors"], dtype=np.uint8)
    color_mask = palette[label_mask]
    overlay = np.clip(
        image_rgb.astype(np.float32) * (1.0 - overlay_alpha)
        + color_mask.astype(np.float32) * overlay_alpha,
        0,
        255,
    ).astype(np.uint8)

    output_dir.mkdir(parents=True, exist_ok=True)
    output_stem = f"{input_image.stem}__{model_name}"
    mask_path = output_dir / f"{output_stem}_mask.png"
    color_path = output_dir / f"{output_stem}_color.png"
    overlay_path = output_dir / f"{output_stem}_overlay.png"

    Image.fromarray(label_mask, mode="L").save(mask_path)
    Image.fromarray(color_mask, mode="RGB").save(color_path)
    Image.fromarray(overlay, mode="RGB").save(overlay_path)

    print(f"Model: {model_name} ({config['stain']}, {config['task']})")
    print(f"Expected image scale: {config['microns_per_pixel']} micrometers/pixel")
    print(f"Device: {device}")
    print(f"Input: {input_image} ({width} x {height})")
    print(f"Mask: {mask_path}")
    print(f"Color mask: {color_path}")
    print(f"Overlay: {overlay_path}")
    print("Label IDs:")
    for label_id, class_name in enumerate(class_names, start=1):
        print(f"  {label_id}: {class_name}")

    return mask_path, color_path, overlay_path


if __name__ == "__main__":
    run_inference(MODEL_NAME, INPUT_IMAGE, OUTPUT_DIR, DEVICE, OVERLAY_ALPHA)
