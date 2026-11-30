import importlib.util
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from qwen_alpha.market import FEATURES
from qwen_alpha.ranking_models import (
    _pairwise_objective, _training_pairs, contextual_features, fit_rankers,
)


_HAS_SCIPY = importlib.util.find_spec("scipy") is not None


def _candidates():
    return tuple(SimpleNamespace(name=name, family=family) for name, family in (
        ("fast", "momentum"), ("low", "volatility"), ("slow", "momentum"), ("held", "drawdown"),
    ))


def _fit_fixture():
    days = np.array([0, 0, 1, 1, 1, 2, 2, 3, 3, 3, 3, 4])
    factors = np.array([0, 1, 0, 1, 2, 0, 1, 0, 1, 2, 3, 2])
    targets = np.array([0.8, -0.7, 0.4, 0.4, -0.3, 0.1, 0.1, 0.6, 0.5, 0.4, 0.3, 0.2])
    samples = SimpleNamespace(day=days, factor=factors, target=targets)
    dates = np.arange(np.datetime64("2024-01-01"), np.datetime64("2024-01-06"))
    data = SimpleNamespace(samples=samples, dates=dates, candidates=_candidates())
    train = [np.array([1, 0]), np.array([4, 2, 3]), np.array([5, 6])]
    evaluate = np.array([9, 7, 8, 11])
    features = np.column_stack(([0, 1, 2, 3, 4, 4, 5, 6, 7, 8, 9, 10], 3 + 7 * (factors == 2)))
    return data, train, evaluate, features.astype(np.float64)


class ContextualFeatures(unittest.TestCase):
    def test_sample_order_shared_rank_support_and_time_causality(self):
        market = np.zeros((7, 4, len(FEATURES)), dtype=np.float32)
        observed = np.ones_like(market, dtype=bool)
        alpha = np.broadcast_to(np.linspace(0, 1, 4, dtype=np.float32)[None, :, None], (7, 4, 4)).copy()
        alpha_observed = np.ones_like(alpha, dtype=bool)
        market[5, :, FEATURES.index("r1")] = [0, 1, 2, 10000]
        observed[5, 3, FEATURES.index("r1")] = False
        observed[5, :, FEATURES.index("vol20")] = False
        alpha[5, :, 0] = [0, 0.5, 0.5, 1]
        alpha[4, :, 0] = [1, 0.7, 0.3, 0]
        alpha_observed[4, 3, 0] = False
        alpha_observed[0, 1:, 0] = False
        samples = SimpleNamespace(day=np.array([5, 1, 5, 0]), factor=np.array([1, 0, 0, 2]),
                                  target=np.zeros(4), asset_count=np.full(4, 4))
        data = SimpleNamespace(market=market, observed=observed, alpha=alpha, alpha_observed=alpha_observed,
                               candidates=_candidates(), samples=samples)
        features, names = contextual_features(data)
        self.assertEqual(features.shape, (4, len(names)))
        self.assertEqual(features.dtype, np.dtype("float64"))
        self.assertEqual(len(names), len(set(names)))
        self.assertTrue(np.isfinite(features).all())

        columns = dict(zip(names, features.T))
        self.assertAlmostEqual(columns["signal_rank_std"][2], np.std([0, 0.5, 0.5, 1]))
        self.assertAlmostEqual(columns["signal_tied_pair_share"][2], 1 / 6)
        np.testing.assert_array_equal(columns["signal_assets"], [4, 4, 4, 4])
        self.assertAlmostEqual(columns["rank_change_1"][2], 2 / 3)
        self.assertEqual(columns["rank_change_1_assets"][2], 3)
        self.assertEqual(columns["rank_change_5"][2], 0)
        self.assertEqual(columns["rank_change_5_assets"][2], 1)
        self.assertEqual(columns["rank_change_5_assets"][1], 0)
        self.assertEqual(columns["rank_change_1_assets"][3], 0)
        self.assertAlmostEqual(columns["rank_cov_r1"][2], 0.125)
        self.assertEqual(columns["rank_cov_r1_assets"][2], 3)
        self.assertEqual(columns["rank_cov_vol20"][2], 0)
        self.assertEqual(columns["rank_cov_vol20_assets"][2], 0)
        np.testing.assert_array_equal(columns["momentum:market_mean_r1"], [0, 0, 1, 0])
        np.testing.assert_array_equal(columns["volatility:market_mean_r1"], [1, 0, 0, 0])
        self.assertAlmostEqual(columns["momentum:market_std_r1"][2], np.std([0, 1, 2]))

        market[~observed] = np.nan
        alpha[~alpha_observed] = np.nan
        samples.target[:] = np.nan
        samples.asset_count[:] = 1
        np.testing.assert_array_equal(contextual_features(data)[0], features)
        market[2:] = 50
        alpha[2:] = 100
        np.testing.assert_array_equal(contextual_features(data)[0][[1, 3]], features[[1, 3]])


class TrainingPairs(unittest.TestCase):
    def test_excludes_ties_and_weights_each_informative_date_equally(self):
        data, train, _, _ = _fit_fixture()
        pairs = _training_pairs(data.samples, train)
        np.testing.assert_array_equal(pairs.rows, [1, 0, 4, 2, 3, 5, 6])
        np.testing.assert_array_equal(pairs.rows[pairs.winner], [0, 2, 3])
        np.testing.assert_array_equal(pairs.rows[pairs.loser], [1, 4, 4])
        np.testing.assert_array_equal(pairs.weight, [0.5, 0.25, 0.25])
        self.assertEqual(pairs.pair_counts, [1, 2, 0])

    def test_requires_unique_dates_and_candidates(self):
        data, train, _, _ = _fit_fixture()
        with self.assertRaisesRegex(ValueError, "one distinct date"):
            _training_pairs(data.samples, [np.array([0, 2])])
        with self.assertRaisesRegex(ValueError, "one distinct date"):
            _training_pairs(data.samples, [train[0], train[0]])
        with self.assertRaisesRegex(ValueError, "candidates must be unique"):
            _training_pairs(data.samples, [np.array([0, 0])])

    def test_reports_eval_factor_without_train_history(self):
        data, train, _, features = _fit_fixture()
        with self.assertRaisesRegex(ValueError, "lack training history: held"):
            fit_rankers(data, train, np.array([10]), features, ("varying", "constant"))

    def test_requires_an_informative_training_date(self):
        data, train, _, features = _fit_fixture()
        with self.assertRaisesRegex(ValueError, "training date with unequal targets"):
            fit_rankers(data, train[-1:], np.array([7, 8]), features, ("varying", "constant"))


@unittest.skipUnless(_HAS_SCIPY, "install the ranking extra")
class PairwiseObjective(unittest.TestCase):
    def test_signed_loss_and_gradient_match_explicit_pairs(self):
        data, train, _, features = _fit_fixture()
        pairs = _training_pairs(data.samples, train)
        factors = data.samples.factor[pairs.rows]
        context = features[pairs.rows, :1]
        params = np.array([0.3, -0.4, 0.1, 0.0, -0.2])
        ridge = 0.005
        loss, gradient = _pairwise_objective(params, factors, context, pairs, ridge)
        logits = np.array([0.9, 0.6, -0.3])
        expected = np.array([0.5, 0.25, 0.25]) @ np.logaddexp(0, -logits)
        self.assertAlmostEqual(loss, expected + 0.5 * ridge * (params @ params))
        eps = 1e-5
        perturbations = eps * np.eye(params.size)
        numeric = np.array([
            (_pairwise_objective(params + step, factors, context, pairs, ridge)[0]
             - _pairwise_objective(params - step, factors, context, pairs, ridge)[0]) / (2 * eps)
            for step in perturbations
        ])
        np.testing.assert_allclose(gradient, numeric, rtol=1e-7, atol=1e-10)
        for magnitude in (1e3, -1e3):
            loss, gradient = _pairwise_objective(magnitude * params, factors, context, pairs, ridge)
            self.assertTrue(np.isfinite(loss) and np.isfinite(gradient).all())

    def test_fit_contract_with_fixed_optimizer_outputs(self):
        data, train, evaluate, features = _fit_fixture()
        names = ("varying", "constant")
        static = np.array([0.0, 0.3, -0.2, 0.0])
        joint = np.array([0.5, -0.7, 0.3, 0.0, 1.2, 0.0])

        def fixed_fit(objective, initial, *, args, method, jac, options):
            self.assertEqual(method, "L-BFGS-B")
            self.assertTrue(jac)
            self.assertEqual(args[-1], 0.005)
            self.assertFalse(initial.any())
            params = static if initial.size == 4 else joint
            loss, gradient = objective(params, *args)
            return SimpleNamespace(x=params, fun=loss, jac=gradient, success=True, status=0,
                                   message="fixed fixture", nit=0, nfev=1)

        with patch("scipy.optimize.minimize", side_effect=fixed_fit) as minimize:
            scores, details = fit_rankers(data, train, evaluate, features, names)
            self.assertEqual(minimize.call_count, 2)
            changed = features.copy()
            changed[evaluate, 0] += 2
            data.samples.target[evaluate] = np.nan
            changed_scores, changed_details = fit_rankers(data, train, evaluate, changed, names)
        factors = data.samples.factor[evaluate]
        scale = np.sqrt(16 / 7)
        np.testing.assert_allclose(scores["factor_train_median"], [-0.3, 0.4, 0.1, -0.3], atol=1e-7)
        np.testing.assert_array_equal(scores["static_pairwise"], static[factors])
        np.testing.assert_array_equal(scores["context_intercept"], joint[factors])
        np.testing.assert_allclose(scores["context_pairwise"], joint[factors] + [4.8, 4.8, 4.8, 7.2] / np.float64(scale))
        np.testing.assert_allclose(changed_scores["context_pairwise"] - scores["context_pairwise"], 2.4 / scale)
        self.assertEqual(details, changed_details)
        self.assertEqual(details["feature_center_by_factor"], [[2, 3], [3, 3], [4, 10], None])
        np.testing.assert_allclose(details["feature_scale"], [scale, 1])
        self.assertIsNone(details["factor_train_medians"][-1])
        self.assertEqual(details["constant_training_features"], ["constant"])
        self.assertEqual((details["train_days"], details["pair_days"], details["train_pairs"]), (3, 2, 3))
        self.assertEqual([row["tied_pairs"] for row in details["pair_counts_by_date"]], [0, 1, 1])
        self.assertEqual(json.loads(json.dumps(details, allow_nan=False)), details)

    def test_reports_optimizer_failure_and_nonfinite_success(self):
        data, train, evaluate, features = _fit_fixture()
        for result, message in (
            (SimpleNamespace(success=False, status=1, message="iteration limit", fun=1.0),
             "static_pairwise optimizer did not converge .* status 1: iteration limit"),
            (SimpleNamespace(success=True, status=0, message="converged", fun=np.nan),
             "static_pairwise nonfinite optimizer output .* status 0: converged"),
        ):
            result.x = result.jac = np.zeros(4)
            with self.subTest(message=message), patch("scipy.optimize.minimize", return_value=result):
                with self.assertRaisesRegex(RuntimeError, message):
                    fit_rankers(data, train, evaluate, features, ("varying", "constant"))


if __name__ == "__main__":
    unittest.main()
