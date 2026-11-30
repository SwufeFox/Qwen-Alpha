import unittest

import numpy as np

from qwen_alpha.market import FEATURES, MarketData
from qwen_alpha.rankic_data import make_folds
from qwen_alpha.research_readout_curve import _budget_fold, _label_panel, _public_panel, _section_statistics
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


class ReadoutLearningCurve(unittest.TestCase):
    def test_asof_labels_ignore_future_outcomes_and_budgets_share_forward_dates(self):
        from types import SimpleNamespace

        dates = np.arange(np.datetime64("2023-01-01"), np.datetime64("2023-01-11"))
        decision = dates.astype("datetime64[s]") + np.timedelta64(2, "h")
        alpha = np.broadcast_to(np.arange(4, dtype=np.float32)[:, None], (len(dates), 4, 1)).copy()
        market = np.zeros((len(dates), 4, len(FEATURES)), dtype=np.float32)
        market[:, :, FEATURES.index("r1")] = alpha[:, :, 0]
        market[4, :, FEATURES.index("r1")] *= -1
        observed = np.ones_like(market, dtype=bool)
        observed[2, :, FEATURES.index("r1")] = False
        data = MarketData(dates, decision, market, observed, alpha, np.ones_like(alpha, dtype=bool),
                          (SimpleNamespace(name="momentum_5", family="momentum"),),
                          ("a", "b", "c", "d"), {}, 1, None)
        labeled = _label_panel(data, "2023-01-02", 4)
        config = {"data": {"decision_hour": 2}, "split": {
            "validation_starts": ["2023-01-06", "2023-01-09"], "test_start": "2023-01-11",
            "gap_days": 0, "max_train_dates": 3, "max_eval_dates": 2, "holdout_families": [],
        }}
        first, second = make_folds(labeled, config, "validation")
        large, small = _budget_fold(first, 3), _budget_fold(first, 1)
        sample_dates = dates[labeled.samples.day]
        self.assertEqual(sample_dates[large.train].astype(str).tolist(),
                         ["2023-01-02", "2023-01-04", "2023-01-05"])
        self.assertEqual(labeled.samples.target[small.train].tolist(), [-1.0])
        np.testing.assert_array_equal(small.evaluate["forward"], large.evaluate["forward"])
        self.assertEqual(sample_dates[second.evaluate["seen"]].astype(str).tolist(),
                         ["2023-01-09", "2023-01-10"])

    def test_section_features_use_matched_assets_and_within_date_scaling(self):
        alpha = np.array([0.0, 0.25, 0.75, 1.0, np.nan, 2e8])
        returns = np.array([-2.0, -1.0, 1.0, 2.0, -1e8, 1e8])
        mask = np.array([True, True, True, True, True, False])
        values = _section_statistics(alpha, mask, returns, mask)
        self.assertAlmostEqual(values[0], 1.0)
        self.assertLess(values[1], 1.0)
        order = [5, 2, 3, 4, 0, 1]
        np.testing.assert_allclose(values, _section_statistics(alpha[order], mask[order],
                                                                9 * returns[order] + 3, mask[order]), atol=1e-15)

    def test_public_alphas_use_only_frozen_closes_and_keep_the_original_channels(self):
        day = np.arange(260, dtype=np.float64)
        close = np.column_stack((20 + day, 20 + day / 2))
        market = np.ones((*close.shape, len(FEATURES)), dtype=np.float32)
        data = MarketData(None, None, market, np.ones_like(market, dtype=bool), None, None, (), (),
                          {"features": {"channels": list(FEATURES)}}, 1, None, close)
        extended = _public_panel(data)
        names = extended.manifest["features"]["channels"]
        self.assertEqual(extended.market.shape[-1], len(FEATURES) + 10 + 75 + 60)
        np.testing.assert_array_equal(extended.market[..., :len(FEATURES)], market)
        np.testing.assert_array_equal(extended.market[251, :, names.index("wq101_009")], [1.0, 0.5])
        np.testing.assert_allclose(extended.market[251, :, names.index("qlib158_ROC5")], close[246] / close[251])
        np.testing.assert_allclose(extended.market[251, :, names.index("qlib360_CLOSE59")], close[192] / close[251])
        close[252:, 0] = np.nan
        revised = _public_panel(data)
        np.testing.assert_array_equal(extended.market[:252], revised.market[:252])
        np.testing.assert_array_equal(extended.observed[:252], revised.observed[:252])
        self.assertFalse(revised.observed[252:, 0, len(FEATURES):].any())


if __name__ == "__main__":
    unittest.main()
