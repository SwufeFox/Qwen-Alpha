import unittest
from datetime import date, timedelta

import numpy as np

from qwen_alpha.ranking_scale import BUDGETS, _average_trials, _summarize_scope, _training_subsets
from qwen_alpha.ranking_study import CONTEXT, MEDIAN, METHODS


class RankingScaleTests(unittest.TestCase):
    def test_smaller_budgets_cover_original_span_without_using_earlier_dates(self):
        original = list(range(16, 27))
        extended = list(range(10, 27))
        runs = {(name, offset): days for name, offset, days in _training_subsets(original, extended)}
        for budget in ("quarter", "half"):
            days = [day for offset in range(BUDGETS[budget]) for day in runs[budget, offset]]
            self.assertEqual(sorted(days), original)
        for offset in range(BUDGETS["quarter"]):
            self.assertLess(set(runs["quarter", offset]), set(runs["half", offset % 2]))
        self.assertEqual(runs["original", 0], original)
        self.assertEqual(runs["extended", 0], extended)

    def test_scale_gain_accounts_for_baseline_learning_and_every_sampling_offset(self):
        dates = [(date(2024, 1, 1) + timedelta(days=i)).isoformat() for i in range(8)]
        settings = {"block_length": 2, "replicates": 40, "seed": 1729, "min_blocks": 2}

        def days(context, baseline):
            return [{"fold": "2024-01-01", "date": day,
                     "realized_rankic": {method: context if method == CONTEXT else baseline for method in METHODS},
                     "selected": {method: ("a", "b", "c") for method in METHODS}}
                    for day in dates]

        trials = {("quarter", offset): days(0.04 + 0.02 * offset, 0.06) for offset in range(4)}
        trials.update({("half", 0): days(0.05, 0.06), ("half", 1): days(0.11, 0.08),
                       ("original", 0): days(0.09, 0.07), ("extended", 0): days(0.10, 0.10)})
        result = _summarize_scope(_average_trials(trials), settings)
        curve = result["mean_rankic"]
        self.assertAlmostEqual(curve["quarter"][CONTEXT], 0.07)
        self.assertAlmostEqual(curve["half"][MEDIAN], 0.07)
        step = result["scale_contrasts"][-1]
        self.assertAlmostEqual(step["context_rankic"]["delta"], 0.01)
        self.assertAlmostEqual(step["context_minus_median"]["delta"], -0.02)
        np.testing.assert_allclose(step["context_minus_median"]["ci"], [-0.02, -0.02])
        self.assertEqual(step["context_rankic"]["n_dates"], len(dates))

    def test_budget_comparisons_reject_shifted_evaluation_dates(self):
        rows = [{"fold": "2024-01-01", "date": "2024-01-01",
                 "realized_rankic": {method: 0.1 for method in METHODS}}]
        by_budget = {budget: rows for budget in BUDGETS}
        by_budget["half"] = [{**rows[0], "date": "2024-01-02"}]
        with self.assertRaisesRegex(ValueError, "identical evaluation dates"):
            _summarize_scope(by_budget, {})


if __name__ == "__main__":
    unittest.main()
