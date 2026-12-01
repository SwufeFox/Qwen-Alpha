from types import SimpleNamespace
import unittest

import numpy as np

from qwen_alpha.market import FEATURES
from qwen_alpha.research_asset_pairs import _calibration, _feature_matrix, _paired_features


class AssetPairFeatures(unittest.TestCase):
    def test_masks_distinguish_zero_association_from_unavailable_pairs(self):
        signal = np.arange(5, dtype=np.float64)
        signal[-1] = np.nan
        observed = np.isfinite(signal)
        values = np.column_stack((signal, [2, 0, 3, 1, 99], np.ones(5), signal))
        value_observed = np.ones_like(values, dtype=bool)
        value_observed[0, -1] = False
        np.testing.assert_allclose(_paired_features(signal, observed, values, value_observed, 4),
                                   [[1, 1], [0, 1], [0, 0], [0, 0]], atol=1e-15)

    def test_marginals_ignore_asset_reassignment_but_pairing_changes(self):
        asset_ranks = np.arange(4, dtype=np.float64)
        market = np.zeros((3, 4, len(FEATURES) + 1))
        market[..., FEATURES.index("r1")] = asset_ranks
        market[..., -1] = -asset_ranks
        alpha = np.broadcast_to(asset_ranks[None, :, None], (3, 4, 1)).copy()
        data = SimpleNamespace(market=market, observed=np.ones_like(market, dtype=bool), alpha=alpha,
                               alpha_observed=np.ones_like(alpha, dtype=bool),
                               samples=SimpleNamespace(day=np.array([1]), factor=np.array([0])),
                               manifest={"features": {"channels": (*FEATURES, "public")}})
        rows = np.array([0])
        original, _, widths = _feature_matrix(data, rows, ["r1"], 4)
        data.market[2] = 1e6
        unchanged, _, _ = _feature_matrix(data, rows, ["r1"], 4)
        np.testing.assert_array_equal(unchanged, original)
        data.alpha[1] = data.alpha[1, ::-1].copy()
        reversed_pairs, _, _ = _feature_matrix(data, rows, ["r1"], 4)
        cutoff = widths["marginal_ridge"]
        np.testing.assert_array_equal(reversed_pairs[:, :cutoff], original[:, :cutoff])
        np.testing.assert_allclose(original[0, cutoff:], [1, 1, -1, 1], atol=1e-15)
        np.testing.assert_allclose(reversed_pairs[0, cutoff:], [-1, 1, 1, 1], atol=1e-15)

    def test_calibration_centers_by_training_factor_and_preserves_constant_columns(self):
        train = np.array([[1.0, 3.0], [3.0, 3.0], [12.0, 4.0], [16.0, 4.0]])
        centers, scale = _calibration(train, np.array([0, 0, 1, 1]), 2)
        np.testing.assert_array_equal(centers, [[2, 3], [14, 4]])
        np.testing.assert_allclose(scale, [np.sqrt(2.5), 1.0])
        np.testing.assert_allclose(train, np.array([[-1, 0], [1, 0], [-2, 0], [2, 0]]) / scale)


if __name__ == "__main__":
    unittest.main()
