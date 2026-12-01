import importlib.util
from types import SimpleNamespace
import unittest

import numpy as np

from qwen_alpha.market import FEATURES
from qwen_alpha.research_market_rotation import (
    _anchor_decoder, _bottleneck_decoder, _bottleneck_loss, _bottleneck_reconstruct,
    _decode, _hidden_assets, _inputs, _intervention_terms,
    _permutations, _reconstruct, _reconstruction_loss, _rotation_label,
)

HAS_TORCH = importlib.util.find_spec("torch") is not None
if HAS_TORCH:
    import torch
    from qwen_alpha.encoder import EncoderConfig, FinancialEncoder, MarketPanelEncoder


class RotationInputs(unittest.TestCase):
    def test_uses_only_asof_r1_and_preserves_missing_cells(self):
        r1 = FEATURES.index("r1")
        market = np.full((62, 4, len(FEATURES)), 1e6, dtype=np.float32)
        market[:, :, r1] = np.arange(62)[:, None]
        mask = np.ones_like(market, dtype=bool)
        mask[59, 1, r1] = False
        market[58, 3, r1] = np.nan
        returns, valid = _inputs(SimpleNamespace(market=market, observed=mask, dates=np.arange(62)), 59)
        np.testing.assert_array_equal(returns[:, 0], np.arange(60))
        self.assertEqual(returns.shape, (60, 4))
        self.assertFalse(valid[59, 1])
        self.assertFalse(valid[58, 3])
        self.assertEqual(np.count_nonzero(valid), 238)

    def test_permutation_preserves_daily_sections_and_recomputes_the_rankic(self):
        values = np.zeros((60, 5))
        values[-10:-5] = [1, 2, 3, 4, 1e6]
        values[-5:] = [1, 2, 3, 4, -1e6]
        mask = np.ones_like(values, dtype=bool)
        mask[-7, 4] = False
        original, count = _rotation_label(values, mask, 4)
        self.assertAlmostEqual(original, 1.0)
        self.assertEqual(count, 4)
        self.assertEqual(_rotation_label(values, mask, 5), (None, 4))
        labels = []
        for shuffled, observed in _permutations(values, mask, "2024-01-01", 8, 1729):
            np.testing.assert_array_equal(shuffled[:-10], values[:-10])
            np.testing.assert_array_equal(shuffled[-5:], values[-5:])
            np.testing.assert_array_equal(shuffled[:, 4], values[:, 4])
            np.testing.assert_array_equal(observed, mask)
            np.testing.assert_array_equal(np.sort(shuffled, axis=1), np.sort(values, axis=1))
            labels.append(_rotation_label(shuffled, observed, 4)[0])
        self.assertLess(min(labels), 0.0)
        self.assertGreater(len(set(labels)), 1)

    def test_mask_samples_half_of_complete_assets(self):
        values = np.zeros((2, 60, 5))
        mask = np.ones_like(values, dtype=bool)
        mask[0, -1, 0] = False
        values[1, -6, 4] = np.nan
        hidden = _hidden_assets(values, mask, np.random.default_rng(11))
        np.testing.assert_array_equal(hidden.sum(axis=1), [2, 2])
        self.assertFalse(hidden[0, 0])
        self.assertFalse(hidden[1, 4])

    def test_centered_tracking_rejects_prediction_collapse_within_a_date(self):
        targets = np.array([[-0.1, 0.1, 0.3], [-0.9, -0.5, -0.1]])
        collapsed = np.broadcast_to(targets.mean(axis=1, keepdims=True), targets.shape)
        collapse = _intervention_terms(targets, collapsed)
        self.assertTrue(np.all(collapse["model_mae"] < collapse["zero_mae"]))
        np.testing.assert_array_equal(collapse["covariance"], [0, 0])
        tracked = _intervention_terms(targets, targets)
        np.testing.assert_array_equal(tracked["model_mae"], [0, 0])
        np.testing.assert_array_equal(tracked["covariance"], tracked["target_variance"])
        self.assertGreater(tracked["target_variance"].sum(), 0)


@unittest.skipUnless(HAS_TORCH, "torch not installed: anchor decoder properties UNTESTED")
class AnchoredReconstruction(unittest.TestCase):
    def setUp(self):
        previous = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, previous)
        torch.set_num_threads(2)
        cfg = EncoderConfig(n_features=1, window=60, patch=5, width=16, heads=4, temporal_layers=1, latents=32)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(11)
            self.encoder = FinancialEncoder(cfg)
            self.decoder = _anchor_decoder(cfg)
            self.returns = torch.randn(2, 60, 4)
        self.observed = torch.ones_like(self.returns, dtype=torch.bool)
        self.hidden = torch.tensor([[True, False, True, False], [False, True, False, True]])

    def test_masked_targets_cannot_change_encoder_or_query_predictions(self):
        z, prediction = _reconstruct(self.encoder, self.decoder, self.returns, self.observed, self.hidden)
        changed = self.returns.clone()
        changed[:, -5:] += self.hidden[:, None, :] * 100
        changed_z, changed_prediction = _reconstruct(self.encoder, self.decoder, changed, self.observed, self.hidden)
        torch.testing.assert_close(changed_z, z, atol=0, rtol=0)
        torch.testing.assert_close(changed_prediction, prediction, atol=0, rtol=0)
        original = _reconstruction_loss(self.encoder, self.decoder, self.returns, self.observed, self.hidden, 1.0)
        modified = _reconstruction_loss(self.encoder, self.decoder, changed, self.observed, self.hidden, 1.0)
        self.assertGreater(float(modified.detach()), float(original.detach()) + 90)

    def test_reconstruction_updates_each_bottleneck_component(self):
        loss = _reconstruction_loss(self.encoder, self.decoder, self.returns, self.observed, self.hidden, 1.0)
        loss.backward()
        for name in ("latent_query", "pool.in_proj_weight", "pool.out_proj.weight", "output_norm.weight"):
            with self.subTest(parameter=name):
                gradient = self.encoder.get_parameter(name).grad
                self.assertIsNotNone(gradient)
                self.assertTrue(torch.isfinite(gradient).all())
                self.assertGreater(float(gradient.norm()), 0)

    def test_asset_permutation_preserves_tokens_and_permutes_outputs(self):
        order = torch.tensor([2, 0, 3, 1])
        z, prediction = _reconstruct(self.encoder, self.decoder, self.returns, self.observed, self.hidden)
        actual_z, actual_prediction = _reconstruct(self.encoder, self.decoder, self.returns[:, :, order],
                                                    self.observed[:, :, order], self.hidden[:, order])
        torch.testing.assert_close(actual_z, z, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(actual_prediction, prediction[:, order], atol=1e-5, rtol=1e-5)

    def test_query_has_no_direct_path_into_prediction(self):
        z = torch.zeros(2, 32, self.encoder.cfg.width)
        anchors = self.returns[:, -10:-5].transpose(1, 2)
        prediction = _decode(self.decoder, anchors, z)
        torch.testing.assert_close(prediction, torch.zeros(2, 4, 5), atol=0, rtol=0)


@unittest.skipUnless(HAS_TORCH, "torch not installed: panel bottleneck properties UNTESTED")
class PanelBottleneckPretraining(unittest.TestCase):
    def setUp(self):
        previous = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, previous)
        torch.set_num_threads(2)
        cfg = EncoderConfig(n_features=1, window=20, patch=5, width=16, heads=4, temporal_layers=1, latents=8)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(17)
            self.encoder = MarketPanelEncoder(cfg)
            self.decoder = _bottleneck_decoder(cfg, n_quantiles=4)
            self.returns = torch.randn(2, 20, 5)
        self.observed = torch.ones_like(self.returns, dtype=torch.bool)
        self.observed[0, -1, 4] = False

    def test_asset_permutation_preserves_tokens_and_quantiles_and_permutes_transitions(self):
        order = torch.tensor([3, 1, 4, 0, 2])
        z, quantiles, transition, _ = _bottleneck_reconstruct(self.encoder, self.decoder, self.returns, self.observed, 4)
        perm_z, perm_q, perm_t, _ = _bottleneck_reconstruct(
            self.encoder, self.decoder, self.returns[:, :, order], self.observed[:, :, order], 4,
        )
        torch.testing.assert_close(perm_z, z, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(perm_q, quantiles, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(perm_t, transition[:, order], atol=1e-5, rtol=1e-5)

    def test_bottleneck_loss_updates_all_pool_and_panel_components_and_blocks_masked_cells(self):
        masked_returns = self.returns.clone()
        masked_returns[0, -1, 4] = float("nan")
        loss, loss_q, loss_t = _bottleneck_loss(
            self.encoder, self.decoder, masked_returns, self.observed, delta=1.0, transition_weight=4.0, n_quantiles=4,
        )
        self.assertGreater(loss_q, 0)
        self.assertGreater(loss_t, 0)
        loss.backward()
        for name in ("latent_query", "pool.in_proj_weight", "pool.out_proj.weight", "output_norm.weight",
                     "bi_cur.weight", "bi_lag.weight", "lag_bias"):
            with self.subTest(parameter=name):
                grad = self.encoder.get_parameter(name).grad
                self.assertIsNotNone(grad)
                self.assertTrue(torch.isfinite(grad).all())
                self.assertGreater(float(grad.norm()), 0)


if __name__ == "__main__":
    unittest.main()
