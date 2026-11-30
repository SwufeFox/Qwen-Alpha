from datetime import date, timedelta
import json
import unittest

from qwen_alpha.reporting import evaluate_predictions


_COMPARISONS = [("primary", "numeric", "joint", "qwen", "joint")]
_ORIGIN = date(2025, 1, 1)


def _pair(day, baseline, candidate, *, fold="validation", factor="momentum", family="price", seed=11):
    common = dict(
        date=(_ORIGIN + timedelta(days=day)).isoformat(), fold=fold, scope="seen",
        factor=factor, family=family, seed=seed, view="joint", target=0.0, assets=32,
    )
    return [dict(common, model="numeric", prediction=baseline), dict(common, model="qwen", prediction=candidate)]


def _report(rows, *, block_length=2, replicates=256, min_blocks=20):
    result = evaluate_predictions(
        rows, comparisons=_COMPARISONS, block_length=block_length,
        replicates=replicates, seed=17, min_blocks=min_blocks,
    )
    json.dumps(result, allow_nan=False)
    return result


def _seen(report):
    return next(entry for entry in report["comparisons"] if entry["scope"] == "seen")


class ReportingTests(unittest.TestCase):
    def test_date_seed_and_factor_weights(self):
        rows = _pair(0, 0.2, 0.1) + _pair(0, 0.8, 0.4, seed=23)
        factors = [("momentum", "price"), ("reversion", "price"), ("volume", "liquidity")]
        for (factor, family), baseline in zip(factors, (0.1, 0.2, 0.3)):
            rows += _pair(1, baseline, baseline / 2, factor=factor, family=family)
            baseline += 0.2
            rows += _pair(1, baseline, baseline / 2, factor=factor, family=family, seed=23)
        report = _report(iter(rows), block_length=1)
        baseline = next(entry for entry in report["metrics"] if entry["model"] == "numeric")
        self.assertAlmostEqual(baseline["mae"], 0.4)
        self.assertEqual((baseline["n_dates"], baseline["n_rows"]), (2, 8))
        self.assertAlmostEqual(baseline["per_seed"][0]["mae"], 0.2)
        self.assertAlmostEqual(baseline["per_seed"][1]["mae"], 0.6)
        self.assertAlmostEqual(baseline["seed_mae_sd"], 0.4 / 2**0.5)
        self.assertEqual({entry["family"] for entry in report["family_metrics"]}, {"price", "liquidity"})
        self.assertAlmostEqual(_seen(report)["baseline_mae"], baseline["mae"])
        self.assertAlmostEqual(_seen(report)["relative_improvement"], 0.5)

    def test_bootstrap_keeps_paired_losses_and_is_deterministic(self):
        rows = []
        for day in range(64):
            loss = 0.1 if day < 32 else 0.9
            rows += _pair(day, loss, loss * 0.75)
        result = _seen(_report(rows))
        self.assertEqual(result, _seen(_report(reversed(rows))))
        self.assertEqual(result["equivalent_blocks"], 32)
        self.assertEqual(result["status"], "engineering_support")
        self.assertTrue(result["supports_at_least_five_percent"])
        self.assertAlmostEqual(result["ci"][0], 0.25)
        self.assertAlmostEqual(result["ci"][1], 0.25)
        self.assertLess(result["absolute_ci"][0], result["absolute_ci"][1])

    def test_segments_preserve_date_weights_without_stitching(self):
        rows = []
        for days, fold, baseline, candidate in [
            (range(2), "early", 1.0, 0.5),
            (range(4, 7), "early", 1.0, 0.9),
            (range(7, 11), "late", 1.0, 1.0),
        ]:
            for day in days:
                rows += _pair(day, baseline, candidate, fold=fold)
        result = _seen(_report(rows, min_blocks=1))
        self.assertEqual([segment["n_dates"] for segment in result["segments"]], [2, 3, 4])
        self.assertEqual(result["equivalent_blocks"], 4)
        self.assertEqual(result["fixed_dates"], 2)
        self.assertEqual(result["status"], "inconclusive")
        self.assertIn("no movable full block", result["reason"])
        self.assertAlmostEqual(result["relative_improvement"], 1.3 / 9)
        for endpoint in result["ci"]:
            self.assertAlmostEqual(endpoint, 1.3 / 9)

    def test_incomplete_method_does_not_emit_paired_effect(self):
        rows = _pair(0, 0.2, 0.1) + _pair(1, 0.4, 0.2)[:1]
        report = _report(rows)
        result = _seen(report)
        self.assertEqual(result["status"], "unpaired")
        self.assertEqual(result["baseline_only_keys"], 1)
        self.assertEqual(result["candidate_only_keys"], 0)
        self.assertIsNone(result["absolute_improvement"])
        self.assertEqual(_seen(_report(rows[:1]))["status"], "missing_method")
        self.assertEqual(report["comparisons"][1]["scope"], "unseen")
        self.assertEqual(report["comparisons"][1]["status"], "missing_method")

    def test_pairing_rejects_inconsistent_targets_and_shared_inventory(self):
        rows = _pair(0, 0.2, 0.1)
        rows[1]["target"] = 0.1
        self.assertIn("Target", _seen(_report(rows))["reason"])
        rows = _pair(0, 0.2, 0.1) + _pair(1, 0.4, 0.2) + _pair(1, 0.6, 0.3, seed=23)
        self.assertIn("Incomplete seed inventory", _seen(_report(rows))["reason"])
        rows = _pair(0, 0.2, 0.1) + _pair(0, 0.6, 0.3, seed=23, factor="volume")
        self.assertIn("Factor inventories", _seen(_report(rows))["reason"])
        rows = _pair(0, 0.2, 0.1) + _pair(0, 0.4, 0.2, fold="second")
        self.assertIn("multiple folds", _seen(_report(rows))["reason"])

    def test_nonfinite_and_duplicate_predictions_are_invalid(self):
        for rows in (_pair(0, 0.2, float("nan")), _pair(0, 0.2, 0.1) * 2):
            with self.subTest(rows=rows):
                result = _seen(_report(rows))
                self.assertEqual(result["status"], "invalid_results")
                self.assertIsNone(result["ci"])

    def test_zero_baselines_keep_absolute_error_and_flag_relative_inference(self):
        rows = [row for day in range(5) for row in _pair(day, 0.0, 0.2)]
        result = _seen(_report(rows, min_blocks=1))
        self.assertEqual(result["status"], "inconclusive")
        self.assertAlmostEqual(result["absolute_improvement"], -0.2)
        self.assertAlmostEqual(result["absolute_ci"][0], -0.2)
        self.assertIsNone(result["relative_improvement"])
        self.assertIsNone(result["ci"])
        self.assertEqual(result["undefined_relative_replicates"], 256)

        rows += _pair(5, 0.4, 0.2)
        result = _seen(_report(rows, block_length=1, min_blocks=1))
        self.assertIsNotNone(result["relative_improvement"])
        self.assertIsNone(result["ci"])
        self.assertGreater(result["undefined_relative_replicates"], 0)
        self.assertIn("bootstrap replicates", result["reason"])

    def test_block_requirement_and_practical_threshold(self):
        few = [row for day in range(8) for row in _pair(day, 0.7, 0.3)]
        result = _seen(_report(few))
        self.assertEqual(result["status"], "inconclusive")
        self.assertIn("need at least 20", result["reason"])
        self.assertIsNotNone(result["ci"])

        for error, expected in [(0.665, "engineering_support"), (0.679, "not_worth_continuing_under_budget")]:
            with self.subTest(error=error):
                rows = [row for day in range(40) for row in _pair(day, 0.7, error)]
                result = _seen(_report(rows))
                self.assertEqual(result["status"], expected)
                self.assertFalse(result["supports_at_least_five_percent"])


if __name__ == "__main__":
    unittest.main()
