import unittest

import numpy as np

from qwen_alpha.research_diagnostics import _asof_rankic


class AsOfRankIC(unittest.TestCase):
    def test_average_ties_on_the_intersection_of_observed_assets(self):
        alpha = np.array([0.2, 0.2, 0.9, 0.5, 0.1, 0.3, np.nan], dtype=np.float32)
        r1 = np.array([2, 1, 0, 1, -9, 9, 2], dtype=np.float32)
        alpha_observed = np.array([True, True, True, True, False, True, True])
        r1_observed = np.array([True, True, True, True, True, False, True])
        score, count = _asof_rankic(alpha, alpha_observed, r1, r1_observed, 4)
        self.assertAlmostEqual(score, -5 / 6, places=15)
        self.assertEqual(count, 4)
        self.assertIsNone(_asof_rankic(alpha, alpha_observed, r1, r1_observed, 5))

    def test_zero_correlation_is_valid_but_constant_input_is_undefined(self):
        scores = np.array([1.0, 2.0, 3.0, 4.0])
        observed = np.ones(4, dtype=bool)
        self.assertEqual(_asof_rankic(scores, observed, scores[[1, 3, 0, 2]], observed, 4), (0.0, 4))
        self.assertIsNone(_asof_rankic(scores, observed, np.ones(4), observed, 4))
        self.assertIsNone(_asof_rankic(np.ones(4), observed, scores, observed, 4))


if __name__ == "__main__":
    unittest.main()
