# Reproducible metric quantification example

This folder is a self-contained, real-case example showing how the six manuscript tubulointerstitial-lesion indices are calculated **after** H&E, PAS, and Masson segmentation masks have been fused, postprocessed, and registered to one PAS reference grid.

It intentionally starts after biopsy/section extraction, whole-slide inference, and registration. The three full-resolution registered JPGs provide visual context; the three lossless label PNGs are the only inputs used by the calculation.

![Registered images and masks for PAS-5FCl-55](preview.jpg)

## Run the example

From this directory, install the two small dependencies and run:

```bash
pip install numpy Pillow
python calculate_metrics.py
```

The script writes `calculated_metrics.csv`, checks every count and value against `expected_metrics.csv`, and prints the six ratios. Existing output is not overwritten unless `OVERWRITE=True` is set at the top of the script.

Expected rounded ratios:

| Metric | Ratio | Percentage |
|---|---:|---:|
| Acute tubular injury | 0.002685 | 0.268496% |
| Chronic tubular atrophy | 0.118313 | 11.831294% |
| Interstitial fibrosis, severity weighted | 0.110499 | 11.049945% |
| Inflammation within fibrosis | 0.103720 | 10.371960% |
| Interstitial inflammation | 0.226866 | 22.686633% |
| Inflammation outside fibrosis | 0.123147 | 12.314674% |

## Included data

```text
metric-quantification/
├── README.md
├── calculate_metrics.py
├── expected_metrics.csv
├── provenance.json
├── preview.jpg
├── images/
│   ├── he_registered.jpg
│   ├── pas_registered.jpg
│   └── masson_registered.jpg
└── masks/
    ├── he_mask.png
    ├── pas_mask.png
    └── masson_mask.png
```

The case is `PAS-5FCl-55`. The three masks are single-channel PNGs on the same `4002 × 4772` PAS pixel grid. Pixel values are integer class IDs, not display intensities. Do not convert them to RGB, rescale them with bilinear interpolation, or save them as JPEG.

`provenance.json` records the original filenames, exact transformations, sizes, and SHA-256 hashes without exposing internal filesystem paths. The published JPGs are byte-for-byte copies of the full registered images. HE and Masson masks were read at full resolution and resized to the PAS grid with Pillow nearest-neighbor interpolation, exactly matching the reported analysis; the PAS mask already defines that grid.

## Required fused label mapping

| Stain | Component labels | Medulla | Background |
|---|---:|---:|---:|
| H&E | 1–6 | 7 | 8 |
| PAS | 1–9 | 10 | 11 |
| Masson | 1–11 | 12 | 13 |

Label `0` represents pixels outside valid registered support. Relevant component labels are H&E `2=Inflammation`; PAS `1=ProximalTubule`, `2=DistalTubule`, `3=TubularAtrophy`, `4=AcuteInjury`; and Masson `7=Fiber+`, `8=Fiber++`, `9=Fiber+++`.

## Exact formulas

Let `PAS_cortex = PAS in {1..9}`.

| ID | Metric | Formula |
|---:|---|---|
| 1 | Acute tubular injury | `count(PAS==4) / count(PAS in {1,2,3,4})` |
| 2 | Chronic tubular atrophy | `count(PAS==3) / count(PAS in {1,2,3,4})` |
| 3 | Interstitial fibrosis | `(0.25×count(Masson==7 & PAS_cortex) + 0.50×count(Masson==8 & PAS_cortex) + 0.75×count(Masson==9 & PAS_cortex)) / count(PAS_cortex)` |
| 4 | Inflammation within fibrosis | `count(HE==2 & Masson in {7,8,9} & PAS_cortex) / count(PAS_cortex)` |
| 5 | Interstitial inflammation | `count(HE==2 & PAS_cortex) / count(PAS_cortex)` |
| 6 | Inflammation outside fibrosis | `(cortical inflammation pixels − cortical inflammation/fibrosis overlap pixels) / count(PAS_cortex)` |

The manuscript equations on pages 5–6 use total cortical area for indices 3–6. Here that area is the PAS reference cortex. In this case, 1,617,586 cortical H&E inflammation pixels split into 739,534 inside the detected fibrosis mask and 878,052 outside it. All three fractions use the same 7,130,128 cortical pixels. The earlier example and expected values are available in [revision 083561d](https://github.com/Pinglab-NUIST/Mouse-kidney-multi-stain/tree/083561d41ad82bb5c0352f2d70b70ed59f4da7b0/metric-quantification).

All ratios are calculated on one registered pixel grid. Multiplying numerator and denominator counts by the same pixel area would cancel and therefore does not change the ratios.
