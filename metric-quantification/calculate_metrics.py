"""Calculate the manuscript indices for the registered-mask example."""

import csv
from pathlib import Path

import numpy as np
from PIL import Image


# Edit these paths to quantify another already-registered triplet.
ROOT = Path(__file__).resolve().parent
MASK_PATHS = {
    "HE": ROOT / "masks" / "he_mask.png",
    "PAS": ROOT / "masks" / "pas_mask.png",
    "MASSON": ROOT / "masks" / "masson_mask.png",
}
EXPECTED_PATH = ROOT / "expected_metrics.csv"
OUTPUT_PATH = ROOT / "calculated_metrics.csv"
OVERWRITE = False

ALLOWED_LABELS = {
    "HE": set(range(0, 9)),       # components 1-6; medulla 7; background 8
    "PAS": set(range(0, 12)),     # components 1-9; medulla 10; background 11
    "MASSON": set(range(0, 14)),  # components 1-11; medulla 12; background 13
}
FIELDS = [
    "metric_id",
    "metric_key",
    "metric_name",
    "numerator_pixels",
    "weighted_numerator_pixels",
    "denominator_pixels",
    "value",
    "percent",
    "reported_rounded_6",
]


def load_mask(modality):
    path = MASK_PATHS[modality]
    if not path.is_file():
        raise FileNotFoundError(path)
    with Image.open(path) as image:
        mask = np.asarray(image)
    if mask.ndim != 2 or not np.issubdtype(mask.dtype, np.integer):
        raise ValueError(f"Expected a single-channel integer mask: {path}")
    observed = set(int(value) for value in np.unique(mask))
    unexpected = sorted(observed - ALLOWED_LABELS[modality])
    if unexpected:
        raise ValueError(f"Unexpected {modality} labels {unexpected}: {path}")
    return mask.astype(np.uint8, copy=False)


def make_metric(metric_id, key, name, numerator, weighted_numerator, denominator):
    if denominator <= 0:
        raise ValueError(f"Metric {metric_id} ({key}) has a zero denominator")
    value = float(weighted_numerator / denominator)
    return {
        "metric_id": metric_id,
        "metric_key": key,
        "metric_name": name,
        "numerator_pixels": int(numerator),
        "weighted_numerator_pixels": float(weighted_numerator),
        "denominator_pixels": int(denominator),
        "value": value,
        "percent": value * 100.0,
        "reported_rounded_6": f"{value:.6f}",
    }


def calculate_metrics(he, pas, masson):
    if not (he.shape == pas.shape == masson.shape):
        raise ValueError(
            f"Masks must share one registered grid: HE={he.shape}, "
            f"PAS={pas.shape}, MASSON={masson.shape}"
        )

    pas_cortex = (pas >= 1) & (pas <= 9)
    cortical_tubule_pixels = np.count_nonzero((pas >= 1) & (pas <= 4))
    cortex_pixels = np.count_nonzero(pas_cortex)
    acute_injury = np.count_nonzero(pas == 4)
    tubular_atrophy = np.count_nonzero(pas == 3)

    mild = np.count_nonzero((masson == 7) & pas_cortex)
    moderate = np.count_nonzero((masson == 8) & pas_cortex)
    severe = np.count_nonzero((masson == 9) & pas_cortex)
    weighted_fibrosis = 0.25 * mild + 0.50 * moderate + 0.75 * severe

    cortical_inflammation = (he == 2) & pas_cortex
    total = np.count_nonzero(cortical_inflammation)
    within = np.count_nonzero(cortical_inflammation & (masson >= 7) & (masson <= 9))
    # Subtract counts before division to retain an exact spatial partition.
    outside = total - within

    return [
        make_metric(
            1, "acute_tubular_injury", "Acute tubular injury (PAS)",
            acute_injury, acute_injury, cortical_tubule_pixels,
        ),
        make_metric(
            2, "chronic_tubular_atrophy", "Chronic tubular atrophy (PAS)",
            tubular_atrophy, tubular_atrophy, cortical_tubule_pixels,
        ),
        make_metric(
            3, "interstitial_fibrosis", "Interstitial fibrosis (Masson, severity weighted)",
            mild + moderate + severe, weighted_fibrosis, cortex_pixels,
        ),
        make_metric(
            4, "inflammation_within_fibrosis", "Inflammation within fibrosis (H&E and Masson)",
            within, within, cortex_pixels,
        ),
        make_metric(
            5, "interstitial_inflammation", "Interstitial inflammation (H&E)",
            total, total, cortex_pixels,
        ),
        make_metric(
            6, "inflammation_outside_fibrosis", "Inflammation outside fibrosis (H&E and Masson)",
            outside, outside, cortex_pixels,
        ),
    ]


def verify_expected(rows):
    if not EXPECTED_PATH.is_file():
        raise FileNotFoundError(EXPECTED_PATH)
    with EXPECTED_PATH.open(newline="", encoding="utf-8") as expected_file:
        expected_rows = list(csv.DictReader(expected_file))
    if len(rows) != len(expected_rows):
        raise AssertionError("The calculated and expected metric counts differ")

    for calculated, expected in zip(rows, expected_rows):
        if (calculated["metric_id"] != int(expected["metric_id"])
                or calculated["metric_key"] != expected["metric_key"]):
            raise AssertionError("The calculated and expected metric order differs")
        for field in ("numerator_pixels", "denominator_pixels"):
            if int(calculated[field]) != int(expected[field]):
                raise AssertionError(
                    f"{calculated['metric_key']}: {field} does not match expected output"
                )
        if not np.isclose(
            float(calculated["weighted_numerator_pixels"]),
            float(expected["weighted_numerator_pixels"]),
            rtol=0.0,
            atol=1e-12,
        ):
            raise AssertionError(
                f"{calculated['metric_key']}: weighted numerator does not match"
            )
        if not np.isclose(
            float(calculated["value"]),
            float(expected["value"]),
            rtol=0.0,
            atol=1e-15,
        ):
            raise AssertionError(f"{calculated['metric_key']}: value does not match")
        if (not np.isclose(calculated["percent"], float(expected["percent"]), rtol=0, atol=1e-12)
                or calculated["reported_rounded_6"] != expected["reported_rounded_6"]):
            raise AssertionError(f"{calculated['metric_key']}: displayed result does not match")


def write_results(rows, output_path=OUTPUT_PATH, overwrite=OVERWRITE):
    if output_path.exists() and not overwrite:
        raise FileExistsError(
            f"Output already exists: {output_path}. "
            "Set OVERWRITE=True only after checking it."
        )
    with output_path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def main(output_path=OUTPUT_PATH, overwrite=OVERWRITE):
    he = load_mask("HE")
    pas = load_mask("PAS")
    masson = load_mask("MASSON")
    rows = calculate_metrics(he, pas, masson)
    verify_expected(rows)
    write_results(rows, output_path=output_path, overwrite=overwrite)

    print("All six values match expected_metrics.csv.")
    print(f"Wrote: {output_path}")
    for row in rows:
        print(
            f"{row['metric_id']}. {row['metric_key']}: "
            f"{row['value']:.12f} ({row['percent']:.6f}%)"
        )
    return rows


if __name__ == "__main__":
    main()
