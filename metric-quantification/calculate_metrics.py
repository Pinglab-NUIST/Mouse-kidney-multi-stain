"""Reproduce the five reported metrics for the included registered-mask example."""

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
    pas_tubules = (pas >= 1) & (pas <= 4)

    acute_injury = np.count_nonzero(pas == 4)
    tubular_atrophy = np.count_nonzero(pas == 3)
    cortical_tubules = np.count_nonzero(pas_tubules)

    fiber_plus = np.count_nonzero((masson == 7) & pas_cortex)
    fiber_double_plus = np.count_nonzero((masson == 8) & pas_cortex)
    fiber_triple_plus = np.count_nonzero((masson == 9) & pas_cortex)
    fibrosis_pixels = fiber_plus + fiber_double_plus + fiber_triple_plus
    weighted_fibrosis = (
        0.25 * fiber_plus + 0.50 * fiber_double_plus + 0.75 * fiber_triple_plus
    )
    masson_components_in_cortex = np.count_nonzero(
        (masson >= 1) & (masson <= 11) & pas_cortex
    )

    # This numerator intentionally follows the reported implementation exactly:
    # it was not clipped a second time by PAS cortex.
    inflammation_within_fibrosis = np.count_nonzero(
        (he == 2) & (masson >= 7) & (masson <= 9)
    )
    pas_cortex_pixels = np.count_nonzero(pas_cortex)

    he_inflammation_in_cortex = np.count_nonzero((he == 2) & pas_cortex)
    he_components_in_cortex = np.count_nonzero(
        (he >= 1) & (he <= 6) & pas_cortex
    )

    return [
        make_metric(
            1,
            "acute_tubular_injury",
            "Acute tubular injury (PAS)",
            acute_injury,
            acute_injury,
            cortical_tubules,
        ),
        make_metric(
            2,
            "chronic_tubular_atrophy",
            "Chronic tubular atrophy (PAS)",
            tubular_atrophy,
            tubular_atrophy,
            cortical_tubules,
        ),
        make_metric(
            3,
            "interstitial_fibrosis",
            "Interstitial fibrosis (Masson, severity weighted)",
            fibrosis_pixels,
            weighted_fibrosis,
            masson_components_in_cortex,
        ),
        make_metric(
            4,
            "inflammation_within_fibrosis",
            "Inflammation within fibrosis (H&E and Masson)",
            inflammation_within_fibrosis,
            inflammation_within_fibrosis,
            pas_cortex_pixels,
        ),
        make_metric(
            5,
            "interstitial_inflammation",
            "Interstitial inflammation (H&E)",
            he_inflammation_in_cortex,
            he_inflammation_in_cortex,
            he_components_in_cortex,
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
        if calculated["metric_key"] != expected["metric_key"]:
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

    print("All five values match expected_metrics.csv.")
    print(f"Wrote: {output_path}")
    for row in rows:
        print(
            f"{row['metric_id']}. {row['metric_key']}: "
            f"{row['value']:.12f} ({row['percent']:.6f}%)"
        )
    return rows


if __name__ == "__main__":
    main()
