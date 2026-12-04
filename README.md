# Mouse Kidney Multi-stain Segmentation

This is the code and model repository for the manuscript **“An automated multi-stain framework for quantitative assessment of tubulointerstitial lesions”** (DOI 10.1186/s12882-026-05536-2).

Standalone PyTorch inference for six semantic-segmentation models used in the main 2025 mouse-kidney analysis across H&E, PAS, and Masson stains.

> **Release scope:** this repository contains the **six main-analysis models** (three stains × two tasks). It does **not** contain the 30 checkpoints generated later for five-fold cross-validation.

![Standalone inference workflow](docs/inference_workflow.svg)

## Released models

| Model key | Stain | Task | Classes | Expected scale | Weight file |
|---|---|---:|---:|---:|---|
| `he_bg_cor_med` | H&E | gross compartments | 3 | 2.0 µm/pixel | `he_bg_cor_med.pth` |
| `he_components` | H&E | tissue components | 6 | 1.0 µm/pixel | `he_components.pth` |
| `pas_bg_cor_med` | PAS | gross compartments | 3 | 2.0 µm/pixel | `pas_bg_cor_med.pth` |
| `pas_components` | PAS | tissue components | 9 | 1.0 µm/pixel | `pas_components.pth` |
| `masson_bg_cor_med` | Masson | gross compartments | 3 | 2.0 µm/pixel | `masson_bg_cor_med.pth` |
| `masson_components` | Masson | tissue components | 11 | 1.0 µm/pixel | `masson_components.pth` |

All weights are bare PyTorch `state_dict` objects. They are tracked with Git LFS because the six files total approximately 390 MB.

## Installation

Python 3.10 or newer is recommended.

```bash
git clone <repository-url>
cd Mouse-kidney-multi-stain
git lfs pull

python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python verify_models.py
```

For a specific CUDA version, install the matching PyTorch and torchvision wheels from the official PyTorch installer before installing the remaining requirements.

## Minimal inference on one RGB image

Open `predict_rgb.py` and edit the configuration block near the top:

```python
MODEL_NAME = "he_components"
INPUT_IMAGE = Path("example_rgb.png")
OUTPUT_DIR = Path("outputs")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
```

Then run:

```bash
python predict_rgb.py
```

The script builds the VGG16-UNet architecture, strictly loads the selected checkpoint, preprocesses one RGB image, and writes:

- `*_mask.png`: one-channel label IDs;
- `*_color.png`: colorized labels;
- `*_overlay.png`: labels blended over the RGB input.

The saved label IDs are **one-based**, matching the original analysis pipeline. For example, `he_bg_cor_med` writes `1=Background`, `2=Medulla`, and `3=Cortex`.

## Input contract

- Input must be an ordinary RGB PNG, JPEG, or TIFF image. Other PIL-readable modes are converted to RGB.
- Physical scale matters. Supply gross-compartment images at **2.0 µm/pixel** and component images at **1.0 µm/pixel**. The script does not guess or change image scale because ordinary RGB files may not contain reliable spacing metadata.
- A 512 × 512 patch is a convenient input size. Other sizes are padded with white pixels on the bottom and right to a multiple of 16, then cropped back after inference.
- The original whole-slide pipeline used overlapping 1024 × 1024 tiles with a 128-pixel discarded margin. This small script is intentionally a **single-image/patch example**, not a whole-slide inference implementation.
- Component models were used with a tissue foreground mask in the original whole-slide pipeline. Without one, the minimal script assigns a component class to every input pixel, including blank background.

## Labels

### Gross compartments (all three stains)

| ID | Class |
|---:|---|
| 1 | Background |
| 2 | Medulla |
| 3 | Cortex |

### H&E components

| ID | Class | ID | Class |
|---:|---|---:|---|
| 1 | NormalTubule | 4 | Artery |
| 2 | Inflammation | 5 | Vein |
| 3 | Glomerulus | 6 | LymphaticVessel |

### PAS components

| ID | Class | ID | Class |
|---:|---|---:|---|
| 1 | ProximalTubule | 6 | Artery |
| 2 | DistalTubule | 7 | Vein |
| 3 | TubularAtrophy | 8 | Fibrosis |
| 4 | AcuteInjury | 9 | InflammatoryInfiltration |
| 5 | Glomerulus |  |  |

### Masson components

| ID | Class | ID | Class |
|---:|---|---:|---|
| 1 | NormalTubule | 7 | Fiber+ |
| 2 | Glomerulus | 8 | Fiber++ |
| 3 | Artery | 9 | Fiber+++ |
| 4 | Vein | 10 | Fiber++++ |
| 5 | LymphaticVessel | 11 | TubularAtrophy |
| 6 | NonspecificFibrosis |  |  |

## Metrics from registered masks

The public metric example starts **after** biopsy/section extraction, whole-slide inference, postprocessing, and cross-stain registration. Given three registered, postprocessed label masks, `calculate_metrics.py` calculates the six indices defined on pages 5–6 of the manuscript proof.

![Registered masks to manuscript indices](docs/metric_workflow.svg)

### Reproducible real-case example

[`metric-quantification/`](metric-quantification/) contains a complete example from case `PAS-5FCl-55`: the three full-resolution registered JPGs, three lossless registered label PNGs on the PAS reference grid, a minimal standalone calculation script, file provenance, and expected output. It requires only NumPy and Pillow and calculates all six example values directly from the included masks.

![Registered images and segmentation masks used by the example](metric-quantification/preview.jpg)

```bash
cd metric-quantification
python calculate_metrics.py
```

The script writes `calculated_metrics.csv` and verifies it against the committed `expected_metrics.csv`. See the [example README](metric-quantification/README.md) for the formulas, label mapping and example counts.

### Batch calculation for additional cases

Organize inputs as one folder per case:

```text
registered_masks/
├── case_001/
│   ├── HE_mask.tif
│   ├── PAS_mask.tif
│   └── MASSON_mask.tif
└── case_002/
    ├── HE_mask.tif
    ├── PAS_mask.tif
    └── MASSON_mask.tif
```

The filenames and folders are configuration variables at the top of `calculate_metrics.py`. Run:

```bash
python calculate_metrics.py
```

Two files are written:

- `metric_outputs/metrics_wide.csv`: one row per case with all six ratios and percentages;
- `metric_outputs/metrics_long.csv`: an audit table retaining numerator pixels, weighted numerator pixels, denominator pixels, value, percentage, and the exact formula.

Existing results are not overwritten unless `OVERWRITE=True` is set explicitly.

### Required postprocessed label mapping

The metric script does not accept the two raw model outputs independently. It expects the final fused masks in which component predictions are retained in cortex and medulla/background are appended:

| Stain | Component labels | Medulla | Background | Registration reference |
|---|---:|---:|---:|---|
| H&E | 1–6 | 7 | 8 | mapped to PAS |
| PAS | 1–9 | 10 | 11 | reference |
| Masson | 1–11 | 12 | 13 | mapped to PAS |

Label `0` is allowed outside valid registered support. Unexpected label values cause the script to stop. PAS defines the reference pixel grid and the common cortex (`PAS in {1..9}`). If H&E or Masson has a different raster size, it is resized to the PAS shape with nearest-neighbor interpolation, matching the original analysis. This size adjustment is not a substitute for spatial registration.

### Manuscript metric definitions

| ID | Output key | Numerator | Denominator |
|---:|---|---|---|
| 1 | `acute_tubular_injury` | `PAS == 4` | `PAS in {1,2,3,4}` |
| 2 | `chronic_tubular_atrophy` | `PAS == 3` | `PAS in {1,2,3,4}` |
| 3 | `interstitial_fibrosis` | `0.25×Masson 7 + 0.50×Masson 8 + 0.75×Masson 9`, each intersected with PAS cortex | PAS cortex |
| 4 | `inflammation_within_fibrosis` | `(H&E == 2) ∩ (Masson in {7,8,9}) ∩ PAS cortex` | PAS cortex (`PAS in {1..9}`) |
| 5 | `interstitial_inflammation` | `(H&E == 2) ∩ PAS cortex` | PAS cortex |
| 6 | `inflammation_outside_fibrosis` | Cortical H&E inflammation pixels minus the pixels counted for metric 4 | PAS cortex |

The manuscript denotes total cortical area by `S_cortex`. This implementation uses the entire PAS reference cortex (labels 1–9) for indices 3–6. Their numerators are restricted to that cortex. Indices 1 and 2 use cortical tubular area as specified in their individual equations. Index 6 subtracts the overlap count from the total inflammation count before dividing by the common denominator. It measures inflammation outside the detected fibrosis mask. Registration gaps and stain-boundary disagreement can affect this residual; inputs should pass the visual registration QC described in the manuscript.

The example values are recalculations from the supplied masks. [Revision 083561d](https://github.com/Pinglab-NUIST/Mouse-kidney-multi-stain/tree/083561d41ad82bb5c0352f2d70b70ed59f4da7b0) preserves the earlier five-output implementation and its expected values. The exact implementation used to generate the cohort results has not been verified.

Run the formula tests with:

```bash
python -m unittest discover -s tests -v
```

## Model and preprocessing details

- Encoder: torchvision VGG16 initialized from ImageNet-1K V1 during training.
- Decoder: three bilinear upsampling blocks with skip concatenation and two 3 × 3 convolutions per block.
- Output: 1 × 1 convolution followed by channel-wise softmax; native output is downsampled by two and is bilinearly restored before `argmax`.
- RGB preprocessing: divide uint8 values by 255, then normalize with ImageNet mean `[0.485, 0.456, 0.406]` and standard deviation `[0.229, 0.224, 0.225]`.
- Main training configuration: batch size 8, random 480 × 480 crops from 512 × 512 patches, Adam with initial learning rate `5e-5`, StepLR (`step_size=10`, `gamma=0.9`), and 101 epochs with the best validation checkpoint retained.

The standalone `model.py` intentionally constructs VGG16 with `weights=None`: the released checkpoint already contains every encoder and decoder parameter, so inference does not download auxiliary weights and does not depend on `pinglib`.

## Checkpoint integrity

Run `python verify_models.py` to verify every SHA-256 checksum and strictly load every state dictionary. Full metadata is available in `models/model_manifest.json`.

| File | SHA-256 |
|---|---|
| `he_bg_cor_med.pth` | `7a65028d01dd503375f8e6f3db77a2cd644597c5a8a8fb6daf3e7d72950634ee` |
| `he_components.pth` | `7a26cb2c1f15cfb08e974aef8de03096152f6c7d567ce451d2d729dd151654f8` |
| `pas_bg_cor_med.pth` | `a92a11edc3fef0be4e97359201b8cfc0b699c3da5543dca1a77baed513f10b4e` |
| `pas_components.pth` | `afc5b3a8aefd79bd88f9a2c86ecdfcc612b4c641d688fffa5f9bd58820f4c5ac` |
| `masson_bg_cor_med.pth` | `71451975aa769ae89c5daac12b337ee6309c702b4ff58e7c47fb6632967f2717` |
| `masson_components.pth` | `f3947cd20b22c2c5f533655fb6b268288462e116e3ba72ef355fe185b2852ee2` |

## Intended use and limitations

These models are provided for research and reproducibility. They were developed on mouse kidney histology from the original study workflow. Performance may change with animal population, tissue preparation, stain protocol, scanner, compression, image scale, or other domain shifts. The outputs require expert review and are not intended for clinical diagnosis or treatment decisions.

The later slide-level five-fold cross-validation was an internal validation experiment. Its 30 fold-specific checkpoints are not included here, and its aggregate results should not be presented as a direct evaluation of these exact six final main-analysis checkpoints.

## Repository layout

```text
.
├── README.md
├── model.py                 # standalone VGG16-UNet
├── model_registry.py        # model paths, classes, colors, scales, checksums
├── predict_rgb.py           # minimal one-image inference
├── calculate_metrics.py     # registered masks -> six manuscript indices
├── verify_models.py         # integrity and strict-load check
├── requirements.txt
├── docs/
│   ├── inference_workflow.svg
│   └── metric_workflow.svg
├── tests/
│   └── test_calculate_metrics.py
├── metric-quantification/     # real registered images/masks and exact example output
│   ├── calculate_metrics.py
│   ├── expected_metrics.csv
│   ├── provenance.json
│   ├── preview.jpg
│   ├── images/
│   └── masks/
└── models/
    ├── model_manifest.json
    └── *.pth                # six main models (Git LFS)
```

## 中文快速说明

本仓库是论文《An automated multi-stain framework for quantitative assessment of tubulointerstitial lesions》的代码与模型仓库，发布的是 2025 年正式分析使用的 6 个主模型，不是后来五折交叉验证生成的 30 个模型。运行前请根据任务保证输入图像分辨率正确：大体分区模型使用 2.0 µm/pixel，组织成分模型使用 1.0 µm/pixel。修改 `predict_rgb.py` 顶部的模型名、输入图片和输出目录后，直接运行 `python predict_rgb.py` 即可。对于指标复现，`metric-quantification/` 已包含一个真实病例的原始配准 JPG、无损分割 PNG、最小计算脚本和预期结果；批量处理其他已融合和配准的 H&E、PAS、Masson 标签掩膜时，可按上述目录结构运行根目录的 `calculate_metrics.py`。

## Before public release

The maintainers still need to add the final code/model license, author list, citation, paper or preprint link, funding acknowledgements, and contact information. Until a license is selected, reuse permissions are not explicitly granted.
