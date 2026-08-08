import unittest

import numpy as np

from calculate_metrics import calculate_reported_metrics


class ReportedMetricTests(unittest.TestCase):
    def test_all_five_formulas(self):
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
        # Includes three registered HE/Masson intersection pixels outside the
        # PAS cortex, matching the reported metric-4 implementation.
        self.assertAlmostEqual(values["inflammation_within_fibrosis"], 7 / 9)
        self.assertAlmostEqual(values["interstitial_inflammation"], 6 / 9)

        fibrosis = results[2]
        self.assertEqual(fibrosis["numerator_pixels"], 6)
        self.assertEqual(fibrosis["weighted_numerator_pixels"], 3.0)
        self.assertEqual(fibrosis["denominator_pixels"], 9)

    def test_shape_mismatch_fails(self):
        mask = np.ones((2, 2), dtype=np.uint8)
        with self.assertRaises(ValueError):
            calculate_reported_metrics(mask, mask, np.ones((3, 2), dtype=np.uint8))


if __name__ == "__main__":
    unittest.main()
