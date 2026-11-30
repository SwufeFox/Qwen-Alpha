import unittest
from types import SimpleNamespace

import numpy as np

from qwen_alpha.rankic_data import Fold
from qwen_alpha.residual_study import history_offsets, inner_fold


class NestedResidualStudy(unittest.TestCase):
    def test_inner_selection_discards_late_or_overlapping_labels(self):
        dates = np.arange(np.datetime64("2024-01-01"), np.datetime64("2024-01-20"))
        decision = dates + np.timedelta64(2, "h")
        label_end = dates + np.timedelta64(2, "D")
        available = label_end + np.timedelta64(1, "h")
        available[3] = decision[10]
        samples = SimpleNamespace(day=np.arange(len(dates)), label_end=label_end,
                                  label_available=available)
        data = SimpleNamespace(samples=samples, decision_time=decision, dates=dates)
        config = {"data": {"decision_hour": 2}, "split": {"gap_days": 0}}
        outer = Fold("2024-01-17", np.arange(14), {"seen": np.arange(16, 19)})
        inner = inner_fold(data, outer, config, days=4)
        self.assertEqual(inner.name, "2024-01-11")
        np.testing.assert_array_equal(inner.evaluate["seen"], [10, 11, 12, 13])
        self.assertNotIn(3, inner.train)
        self.assertNotIn(8, inner.train)
        self.assertIn(7, inner.train)

    def test_factor_offsets_use_only_rows_of_the_current_fit(self):
        samples = SimpleNamespace(target=np.array([0.2, 0.7, -0.2, -0.1, 0.9], dtype=np.float32),
                                  factor=np.array([0, 1, 0, 1, 2]))
        data = SimpleNamespace(samples=samples, candidates=[None, None, None])
        fold = Fold("fit", np.array([0, 1, 2]), {"seen": np.array([3, 4])})
        first = history_offsets(data, fold)
        samples.target[fold.evaluate["seen"]] = [-0.9, -0.9]
        np.testing.assert_array_equal(history_offsets(data, fold), first)
        np.testing.assert_allclose(first[:2], [0.0, 0.7])
        self.assertTrue(np.isnan(first[2]))


if __name__ == "__main__":
    unittest.main()
