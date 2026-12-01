from datetime import date, timedelta
import math
import unittest

from qwen_alpha.research_rotation_metrics import evaluate_rotation


_FOLDS = ["2023-01-01", "2023-01-05"]
_PROTOCOL = {
    "price_config": {"data": {"min_assets": 2, "assets": ["a", "b"]},
                     "split": {"validation_starts": _FOLDS, "test_start": "2023-01-09"}},
    "intervention": {"permutations_per_date": 8, "baseline": 0.0},
    "inference": {"block_length": 2, "replicates": 20, "seed": 1729, "min_blocks": 4},
    "gates": {"min_evaluation_coverage": 0.95, "min_mae_improvement_vs_median": 0.05},
}


def _predictions(*, collapsed=False, constant_targets=False):
    natural, permutations = [], []
    for fold in _FOLDS:
        for offset in range(4):
            day = (date.fromisoformat(fold) + timedelta(days=offset)).isoformat()
            key = {"fold": fold, "date": day, "assets": 2}
            natural.append({**key, "target": 0.5, "random": 0.0, "pretrained": 0.45, "median": 0.0})
            for draw in range(8):
                target = 0.5 if constant_targets else (draw + 11) / 32
                permutations.append({**key, "permutation": draw, "original_target": 0.5,
                                     "target": target, "original_random": 0.0, "random": 0.0,
                                     "original_pretrained": 0.45, "pretrained": 0.5 if collapsed else target})
    return natural, permutations


class RotationMetrics(unittest.TestCase):
    def test_within_date_tracking_is_required_even_when_mae_improves(self):
        tracked = evaluate_rotation(*_predictions(), _PROTOCOL)
        self.assertTrue(tracked["gates"]["overall"])
        self.assertEqual(tracked["intervention"]["pretrained"]["pooled"]["tracking_slope"], 1.0)

        collapsed = evaluate_rotation(*_predictions(collapsed=True), _PROTOCOL)
        self.assertTrue(collapsed["gates"]["intervention_mae"])
        self.assertEqual(collapsed["intervention"]["pretrained"]["pooled"]["tracking_slope"], 0.0)
        self.assertFalse(collapsed["gates"]["intervention_tracking"])
        self.assertFalse(collapsed["gates"]["overall"])

    def test_zero_label_variance_is_inconclusive(self):
        result = evaluate_rotation(*_predictions(constant_targets=True), _PROTOCOL)
        self.assertIsNone(result["intervention"]["pretrained"]["pooled"]["tracking_slope"])
        self.assertIsNone(result["intervention"]["pretrained"]["pooled"]["tracking_slope_ci"])
        self.assertEqual(result["gates"]["status"], "inconclusive")

    def test_rejects_malformed_pairs(self):
        natural, permutations = _predictions()
        for rows, shuffled, message in (
            ([*natural, natural[0]], permutations, "Duplicate natural"),
            (natural, permutations[:-1], "Missing rotation permutations"),
            (natural, [*permutations, permutations[0]], "duplicate rotation permutation"),
            (natural, [{**permutations[0], "permutation": 8}, *permutations[1:]], "Unexpected"),
            (natural, [{**permutations[0], "original_target": 0.49}, *permutations[1:]], "reference differs"),
            (natural, [{**permutations[0], "target": math.nan}, *permutations[1:]], "Invalid rotation target"),
        ):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                evaluate_rotation(rows, shuffled, _PROTOCOL)
