import runpy
import unittest
from pathlib import Path

import numpy as np

from calculate_metrics import calculate_reported_metrics


class ReportedMetricTests(unittest.TestCase):
    def test_all_six_formulas(self):
        pas = np.asarray(
            [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 0]],
            dtype=np.uint8,
        )
        he = np.asarray(
            [[2, 1, 2, 2], [2, 1, 2, 1], [2, 2, 2, 2]],
            dtype=np.uint8,
        )
        masson = np.asarray(
            [[7, 8, 9, 6], [7, 8, 9, 11], [1, 7, 8, 9]],
            dtype=np.uint8,
        )

        results = calculate_reported_metrics(he, pas, masson)
        values = {result["metric_key"]: result["value"] for result in results}

        self.assertAlmostEqual(values["acute_tubular_injury"], 1 / 4)
        self.assertAlmostEqual(values["chronic_tubular_atrophy"], 1 / 4)
        self.assertAlmostEqual(values["interstitial_fibrosis"], 3 / 9)
        self.assertAlmostEqual(values["inflammation_within_fibrosis"], 4 / 9)
        self.assertAlmostEqual(values["interstitial_inflammation"], 6 / 9)
        self.assertAlmostEqual(values["inflammation_outside_fibrosis"], 2 / 9)

        fibrosis = results[2]
        self.assertEqual(fibrosis["numerator_pixels"], 6)
        self.assertEqual(fibrosis["weighted_numerator_pixels"], 3.0)
        self.assertEqual(fibrosis["denominator_pixels"], 9)

    def test_cortical_denominator_with_disagreeing_stain_boundaries(self):
        pas = np.array([[4, 3, 5, 5, 9, 9, 10, 11, 0]])
        he = np.array([[2, 2, 7, 2, 2, 0, 2, 2, 2]])
        masson = np.array([[7, 6, 9, 10, 12, 0, 7, 8, 9]])
        ati, ta, fibrosis, within, total, outside = calculate_reported_metrics(he, pas, masson)
        self.assertEqual([ati["denominator_pixels"], ta["denominator_pixels"]], [2, 2])
        for row in (fibrosis, within, total, outside):
            self.assertEqual(row["denominator_pixels"], 6)
        self.assertEqual(fibrosis["weighted_numerator_pixels"], 1.0)
        self.assertEqual([row["numerator_pixels"] for row in (within, total, outside)], [1, 4, 3])
        self.assertAlmostEqual(total["value"], within["value"] + outside["value"])

    def test_zero_lesion_area_and_undefined_tubular_denominator(self):
        mask = np.ones((1, 2), dtype=np.uint8)
        self.assertEqual([m["value"] for m in calculate_reported_metrics(mask, mask, mask)], [0] * 6)
        with self.assertRaisesRegex(ValueError, "zero denominator"):
            calculate_reported_metrics(mask, np.full_like(mask, 5), mask)

    def test_shape_mismatch_fails(self):
        mask = np.ones((2, 2), dtype=np.uint8)
        with self.assertRaises(ValueError):
            calculate_reported_metrics(mask, mask, np.ones((3, 2), dtype=np.uint8))

    def test_batch_and_standalone_match_reference_case(self):
        script = Path(__file__).resolve().parents[1] / "metric-quantification" / "calculate_metrics.py"
        example = runpy.run_path(str(script))
        masks = [example["load_mask"](stain) for stain in ("HE", "PAS", "MASSON")]
        expected = example["calculate_metrics"](*masks)
        example["verify_expected"](expected)

        batch = calculate_reported_metrics(*masks)
        self.assertEqual(len(batch), len(expected))
        for actual, reference in zip(batch, expected):
            for key in reference.keys() - {"reported_rounded_6"}:
                self.assertEqual(actual[key], reference[key], (reference["metric_key"], key))


if __name__ == "__main__":
    unittest.main()
