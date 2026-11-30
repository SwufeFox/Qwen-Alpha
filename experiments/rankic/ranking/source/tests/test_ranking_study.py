import unittest
from types import SimpleNamespace

import numpy as np

from qwen_alpha.ranking_study import METHODS, decision_eligibility, evaluate_fold, matched_days, pair_statistics


class CandidateRankingStudy(unittest.TestCase):
    def test_missing_label_drops_the_date_instead_of_the_candidate(self):
        dates = np.arange(np.datetime64("2024-01-01"), np.datetime64("2024-01-04"))
        names = ["c", "a", "d", "b"]
        candidates = [SimpleNamespace(name=name, family="drawdown" if name == "d" else "seen") for name in names]
        alpha = np.broadcast_to(np.array([[0., 0., 0., 0.], [1., 1., 1., 1.]]), (3, 2, 4)).copy()
        observed = np.ones_like(alpha, dtype=bool)
        observed[2, 0, 1] = False
        samples = SimpleNamespace(day=np.array([0, 0, 0, 0, 1, 1]), factor=np.array([0, 1, 2, 3, 0, 1]),
                                  asset_count=np.full(6, 2), target=np.array([-.6, .5, .9, .4, .1, .5]),
                                  label_available=np.full(6, np.datetime64("2024-02-01")))
        data = SimpleNamespace(candidates=candidates, alpha=alpha, alpha_observed=observed,
                               samples=samples, dates=dates, assets=("a", "b"))
        eligibility = decision_eligibility(data, {"drawdown"})
        self.assertTrue(eligibility[1, 3])
        days, audit = matched_days(data, np.arange(6), eligibility, dates[0], np.datetime64("2024-01-04"))
        self.assertEqual(audit["full_labels_unavailable_dates"], 1)
        self.assertEqual(audit["insufficient_eligible_dates"], 1)
        np.testing.assert_array_equal(days, [[0, 1, 3]])
        scores = {method: np.zeros(3) for method in METHODS}
        daily, rankings = evaluate_fold(data, "fold", days, scores)
        self.assertEqual(daily[0]["selected"][METHODS[0]], ("a", "b", "c"))
        self.assertAlmostEqual(daily[0]["realized_rankic"][METHODS[0]], 0.1)
        self.assertEqual({entry["factor"] for entry in rankings}, {"a", "b", "c"})

    def test_paired_rankic_improvement_uses_only_matched_daily_sets(self):
        dates = np.arange(np.datetime64("2024-01-01"), np.datetime64("2024-01-09"))
        daily = [{"fold": "fold", "date": str(date), "realized_rankic": {"base": 0.12, "candidate": 0.17},
                  "selected": {"base": ("a", "b", "c"), "candidate": ("a", "d", "b")}}
                 for date in dates]
        settings = {"block_length": 2, "replicates": 50, "seed": 11, "min_blocks": 2}
        result = pair_statistics(daily, [("difference", "base", "candidate")], settings)[0]
        self.assertAlmostEqual(result["rankic_improvement"], 0.05)
        np.testing.assert_allclose(result["ci"], [0.05, 0.05])
        self.assertEqual(result["changed_dates"], 8)
        self.assertAlmostEqual(result["mean_selected_overlap"], 2 / 3)
        self.assertTrue(result["inference_supported"])


if __name__ == "__main__":
    unittest.main()
