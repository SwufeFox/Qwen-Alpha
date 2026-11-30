import unittest
from types import SimpleNamespace

import numpy as np

from qwen_alpha.market import FEATURES
from qwen_alpha.rankic_data import Fold, FoldInputs, make_folds


class ForwardFolds(unittest.TestCase):
    def test_maturity_and_held_out_families(self):
        dates = np.arange(np.datetime64("2024-01-01"), np.datetime64("2024-02-10"))
        day = np.repeat(np.arange(len(dates) - 6), 2)
        factor = np.tile([0, 1], len(dates) - 6)
        label_end = (dates[day] + np.timedelta64(6, "D")).astype("datetime64[s]")
        available = label_end + np.timedelta64(1, "h")
        late = np.flatnonzero((day == 3) & (factor == 0))[0]
        available[late] = np.datetime64("2024-01-15T02:00:00")
        data = SimpleNamespace(dates=dates, decision_time=dates + np.timedelta64(2, "h"),
                               candidates=[SimpleNamespace(family="fit"), SimpleNamespace(family="holdout")],
                               samples=SimpleNamespace(day=day, factor=factor, label_end=label_end,
                                                       label_available=available))
        config = {"data": {"decision_hour": 2, "end": "2024-02-10"}, "split": {
            "validation_starts": ["2024-01-15", "2024-01-23"], "test_start": "2024-02-01",
            "holdout_families": ["holdout"], "gap_days": 0, "max_train_dates": None, "max_eval_dates": None,
        }}
        first, second = make_folds(data, config, "validation")
        self.assertNotIn(late, first.train)
        self.assertIn(late, second.train)
        self.assertTrue((factor[first.train] == 0).all())
        self.assertTrue((label_end[first.train] < np.datetime64("2024-01-15")).all())
        self.assertNotIn("unseen", first.evaluate)
        self.assertTrue((label_end[first.evaluate["seen"]] < np.datetime64("2024-01-23")).all())
        outer = make_folds(data, config, "test")[0]
        self.assertTrue((label_end[outer.train] < np.datetime64("2024-02-01")).all())
        self.assertTrue((factor[outer.evaluate["unseen"]] == 1).all())
        self.assertTrue((dates[day[outer.evaluate["seen"]]] >= np.datetime64("2024-02-01")).all())

    def test_normalization_and_factor_windows(self):
        channels = len(FEATURES)
        market = np.arange(8 * 4 * channels, dtype=np.float32).reshape(8, 4, channels)
        alpha = np.arange(8 * 4 * 2, dtype=np.float32).reshape(8, 4, 2)
        data = SimpleNamespace(window=3, market=market, alpha=alpha,
                               observed=np.ones_like(market, dtype=bool), alpha_observed=np.ones_like(alpha, dtype=bool),
                               samples=SimpleNamespace(day=np.array([2, 2, 3, 7]), factor=np.array([0, 1, 1, 1])),
                               candidates=[SimpleNamespace(descriptor=[1, 0]), SimpleNamespace(descriptor=[0, 1])])
        fold = Fold("pilot", np.array([0, 1, 2]), {"seen": np.array([3])})
        inputs = FoldInputs(data, fold)
        np.testing.assert_allclose(inputs.normalization["mean"], market[:4].mean(axis=(0, 1)))
        data.market[4:] = -1e9
        np.testing.assert_array_equal(FoldInputs(data, fold).normalization["mean"], inputs.normalization["mean"])
        panels = inputs.batch(np.array([0, 3]), "joint")
        np.testing.assert_array_equal(panels["alpha"], np.stack((alpha[0:3, :, 0], alpha[5:8, :, 1])))
        market_only = inputs.batch(np.array([0, 3]), "market", small_window=2, small_assets=3)
        self.assertEqual(market_only["market"].shape, (2, 2, 3, channels))
        self.assertFalse(market_only["alpha_observed"].any())
        np.testing.assert_array_equal(market_only["candidate"], panels["candidate"])


if __name__ == "__main__":
    unittest.main()
