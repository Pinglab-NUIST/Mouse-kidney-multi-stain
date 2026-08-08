"""Calculate the five reported injury metrics from registered label masks."""

import csv
import gc
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image


# -----------------------------------------------------------------------------
# Configuration: one subfolder per case, containing these three registered and
# postprocessed label masks. Edit the paths/names, then run this file directly.
# -----------------------------------------------------------------------------
INPUT_ROOT = Path("registered_masks")
OUTPUT_DIR = Path("metric_outputs")
MASK_FILENAMES = {
    "HE": "HE_mask.tif",
    "PAS": "PAS_mask.tif",
    "MASSON": "MASSON_mask.tif",
}
RESIZE_TO_PAS_GRID = True
OVERWRITE = False


ALLOWED_LABELS = {
    "HE": set(range(0, 9)),       # 0; components 1-6; medulla 7; background 8
    "PAS": set(range(0, 12)),     # 0; components 1-9; medulla 10; background 11
    "MASSON": set(range(0, 14)),  # 0; components 1-11; medulla 12; background 13
}


def read_label_mask(mask_path):
    """Read a single-channel integer label mask from TIFF/PNG or another PIL format."""
    mask_path = Path(mask_path)
    if not mask_path.is_file():
        raise FileNotFoundError(mask_path)

    if mask_path.suffix.lower() in {".tif", ".tiff"}:
        mask = tifffile.imread(mask_path)
    else:
        with Image.open(mask_path) as image:
            mask = np.asarray(image)

    mask = np.asarray(mask)
    if mask.ndim == 3 and mask.shape[-1] in {3, 4}:
        rgb = mask[..., :3]
        if not (np.array_equal(rgb[..., 0], rgb[..., 1]) and np.array_equal(rgb[..., 0], rgb[..., 2])):
            raise ValueError(f"RGB mask channels are not identical: {mask_path}")
        mask = rgb[..., 0]
    if mask.ndim != 2:
        raise ValueError(f"Expected one 2D label plane in {mask_path}, got shape {mask.shape}")
    if not np.issubdtype(mask.dtype, np.integer):
        if not np.all(np.isfinite(mask)) or not np.all(mask == np.round(mask)):
            raise ValueError(f"Mask must contain finite integer labels: {mask_path}")
    if mask.size == 0:
        raise ValueError(f"Mask is empty: {mask_path}")
    if np.min(mask) < 0 or np.max(mask) > 255:
        raise ValueError(f"Mask labels must be in the uint8 range 0-255: {mask_path}")
    return mask.astype(np.uint8, copy=False)


def validate_labels(mask, modality, mask_path):
    observed = set(int(value) for value in np.unique(mask))
    unexpected = sorted(observed - ALLOWED_LABELS[modality])
    if unexpected:
        raise ValueError(
            f"Unexpected {modality} labels {unexpected} in {mask_path}. "
            "The metric code expects postprocessed masks with the published label mapping."
        )


def resize_mask_nearest(mask, target_shape):
    """Match the original analysis: nearest-neighbor resize onto the PAS grid."""
    if mask.shape == target_shape:
        return mask
    resized = Image.fromarray(mask).resize(
        (target_shape[1], target_shape[0]),
        Image.Resampling.NEAREST,
    )
    return np.asarray(resized, dtype=np.uint8)


def make_metric(metric_id, key, name, numerator_pixels, weighted_numerator_pixels,
                denominator_pixels, formula):
    if denominator_pixels <= 0:
        raise ValueError(f"Metric {metric_id} ({key}) has a zero denominator")
    value = float(weighted_numerator_pixels / denominator_pixels)
    return {
        "metric_id": metric_id,
        "metric_key": key,
        "metric_name": name,
        "numerator_pixels": int(numerator_pixels),
        "weighted_numerator_pixels": float(weighted_numerator_pixels),
        "denominator_pixels": int(denominator_pixels),
        "value": value,
        "percent": value * 100.0,
        "formula": formula,
    }


def calculate_reported_metrics(he_mask, pas_mask, masson_mask):
    """Return the five metrics used in the final 2025-11-07 analysis."""
    if not (he_mask.shape == pas_mask.shape == masson_mask.shape):
        raise ValueError(
            f"Masks must share one pixel grid: HE={he_mask.shape}, "
            f"PAS={pas_mask.shape}, MASSON={masson_mask.shape}"
        )

    # PAS labels 1-9 are component labels inside the PAS-defined cortex.
    pas_cortex = (pas_mask >= 1) & (pas_mask <= 9)
    pas_tubules = (pas_mask >= 1) & (pas_mask <= 4)

    # Metric 1: PAS AcuteInjury / PAS cortical tubules.
    acute_injury = pas_mask == 4
    metric_1 = make_metric(
        1,
        "acute_tubular_injury",
        "Acute tubular injury (PAS)",
        np.count_nonzero(acute_injury),
        np.count_nonzero(acute_injury),
        np.count_nonzero(pas_tubules),
        "count(PAS==4) / count(PAS in {1,2,3,4})",
    )

    # Metric 2: PAS TubularAtrophy / PAS cortical tubules.
    tubular_atrophy = pas_mask == 3
    metric_2 = make_metric(
        2,
        "chronic_tubular_atrophy",
        "Chronic tubular atrophy (PAS)",
        np.count_nonzero(tubular_atrophy),
        np.count_nonzero(tubular_atrophy),
        np.count_nonzero(pas_tubules),
        "count(PAS==3) / count(PAS in {1,2,3,4})",
    )

    # Metric 3: severity-weighted Masson fibrosis inside the PAS cortex.
    fiber_plus = (masson_mask == 7) & pas_cortex
    fiber_double_plus = (masson_mask == 8) & pas_cortex
    fiber_triple_plus = (masson_mask == 9) & pas_cortex
    masson_components_in_pas_cortex = (
        (masson_mask >= 1) & (masson_mask <= 11) & pas_cortex
    )
    fibrosis_pixels = (
        np.count_nonzero(fiber_plus)
        + np.count_nonzero(fiber_double_plus)
        + np.count_nonzero(fiber_triple_plus)
    )
    weighted_fibrosis_pixels = (
        0.25 * np.count_nonzero(fiber_plus)
        + 0.50 * np.count_nonzero(fiber_double_plus)
        + 0.75 * np.count_nonzero(fiber_triple_plus)
    )
    metric_3 = make_metric(
        3,
        "interstitial_fibrosis",
        "Interstitial fibrosis (Masson, severity weighted)",
        fibrosis_pixels,
        weighted_fibrosis_pixels,
        np.count_nonzero(masson_components_in_pas_cortex),
        "(0.25*count(MASSON==7 & PAS_cortex) + "
        "0.50*count(MASSON==8 & PAS_cortex) + "
        "0.75*count(MASSON==9 & PAS_cortex)) / "
        "count(MASSON in {1..11} & PAS_cortex)",
    )

    # Metric 4 exactly reproduces the reported 2025-11-07 implementation:
    # its numerator is the registered HE/Masson intersection, while its
    # denominator is the PAS cortex. The numerator was not clipped again by
    # PAS_cortex in that implementation; preserving this detail is necessary
    # for exact reproduction of the reported values.
    inflammation_within_fibrosis = (
        (he_mask == 2) & (masson_mask >= 7) & (masson_mask <= 9)
    )
    metric_4 = make_metric(
        4,
        "inflammation_within_fibrosis",
        "Inflammation within fibrosis (H&E and Masson)",
        np.count_nonzero(inflammation_within_fibrosis),
        np.count_nonzero(inflammation_within_fibrosis),
        np.count_nonzero(pas_cortex),
        "count(HE==2 & MASSON in {7,8,9}) / count(PAS in {1..9})",
    )

    # Metric 5: HE inflammation fraction inside the PAS-defined cortex.
    he_inflammation_in_pas_cortex = (he_mask == 2) & pas_cortex
    he_components_in_pas_cortex = (
        (he_mask >= 1) & (he_mask <= 6) & pas_cortex
    )
    metric_5 = make_metric(
        5,
        "interstitial_inflammation",
        "Interstitial inflammation (H&E)",
        np.count_nonzero(he_inflammation_in_pas_cortex),
        np.count_nonzero(he_inflammation_in_pas_cortex),
        np.count_nonzero(he_components_in_pas_cortex),
        "count(HE==2 & PAS_cortex) / count(HE in {1..6} & PAS_cortex)",
    )

    return [metric_1, metric_2, metric_3, metric_4, metric_5]


def process_case(case_dir):
    case_id = case_dir.name
    paths = {
        modality: case_dir / filename
        for modality, filename in MASK_FILENAMES.items()
    }

    pas_mask = read_label_mask(paths["PAS"])
    validate_labels(pas_mask, "PAS", paths["PAS"])

    he_mask = read_label_mask(paths["HE"])
    validate_labels(he_mask, "HE", paths["HE"])
    if he_mask.shape != pas_mask.shape:
        if not RESIZE_TO_PAS_GRID:
            raise ValueError(
                f"{case_id}: HE shape {he_mask.shape} differs from PAS shape {pas_mask.shape}"
            )
        he_mask = resize_mask_nearest(he_mask, pas_mask.shape)
        gc.collect()

    masson_mask = read_label_mask(paths["MASSON"])
    validate_labels(masson_mask, "MASSON", paths["MASSON"])
    if masson_mask.shape != pas_mask.shape:
        if not RESIZE_TO_PAS_GRID:
            raise ValueError(
                f"{case_id}: MASSON shape {masson_mask.shape} differs from PAS shape {pas_mask.shape}"
            )
        masson_mask = resize_mask_nearest(masson_mask, pas_mask.shape)
        gc.collect()

    results = calculate_reported_metrics(he_mask, pas_mask, masson_mask)
    for result in results:
        result["case_id"] = case_id
        result["reference_height"] = int(pas_mask.shape[0])
        result["reference_width"] = int(pas_mask.shape[1])
    return results


def write_csv(path, rows, fieldnames):
    if path.exists() and not OVERWRITE:
        raise FileExistsError(
            f"Output already exists: {path}. Set OVERWRITE=True only after checking it."
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    if not INPUT_ROOT.is_dir():
        raise FileNotFoundError(
            f"Input root not found: {INPUT_ROOT}\n"
            "Create one subfolder per case as documented in README.md."
        )
    case_dirs = sorted(path for path in INPUT_ROOT.iterdir() if path.is_dir())
    if not case_dirs:
        raise RuntimeError(f"No case folders found in {INPUT_ROOT}")

    long_rows = []
    wide_rows = []
    for index, case_dir in enumerate(case_dirs, start=1):
        print(f"Processing {index}/{len(case_dirs)}: {case_dir.name}")
        case_results = process_case(case_dir)
        long_rows.extend(case_results)

        wide_row = {
            "case_id": case_dir.name,
            "reference_height": case_results[0]["reference_height"],
            "reference_width": case_results[0]["reference_width"],
        }
        for result in case_results:
            wide_row[result["metric_key"]] = result["value"]
            wide_row[result["metric_key"] + "_percent"] = result["percent"]
        wide_rows.append(wide_row)

    long_fields = [
        "case_id",
        "reference_height",
        "reference_width",
        "metric_id",
        "metric_key",
        "metric_name",
        "numerator_pixels",
        "weighted_numerator_pixels",
        "denominator_pixels",
        "value",
        "percent",
        "formula",
    ]
    wide_fields = list(wide_rows[0])
    long_path = OUTPUT_DIR / "metrics_long.csv"
    wide_path = OUTPUT_DIR / "metrics_wide.csv"
    existing_outputs = [path for path in (long_path, wide_path) if path.exists()]
    if existing_outputs and not OVERWRITE:
        raise FileExistsError(
            "Refusing to overwrite existing outputs: "
            + ", ".join(str(path) for path in existing_outputs)
            + ". Set OVERWRITE=True only after checking them."
        )
    write_csv(long_path, long_rows, long_fields)
    write_csv(wide_path, wide_rows, wide_fields)
    print(f"Wrote: {long_path}")
    print(f"Wrote: {wide_path}")


if __name__ == "__main__":
    main()
