import importlib.util
import unittest

from qwen_alpha.research_market_rotation import _encode_market

HAS_TORCH = importlib.util.find_spec("torch") is not None
if HAS_TORCH:
    import torch
    from qwen_alpha.encoder import EncoderConfig, FinancialEncoder, MarketPanelEncoder, _LastPatchEncoder


@unittest.skipUnless(HAS_TORCH, "torch not installed: rotation control encoder properties UNTESTED")
class RotationControlEncoderTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)
        self.cfg = EncoderConfig(
            n_features=1, window=12, patch=4, width=16, heads=2, temporal_layers=1, latents=3,
        )
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(19)
            self.full = FinancialEncoder(self.cfg).eval()
            self.variants = {}
            for cross_assets_first in (False, True):
                torch.manual_seed(19)
                self.variants[cross_assets_first] = _LastPatchEncoder(
                    self.cfg, cross_assets_first=cross_assets_first,
                ).eval()
        generator = torch.Generator().manual_seed(41)
        self.returns = torch.randn(2, self.cfg.window, 4, generator=generator)
        self.observed = torch.ones_like(self.returns, dtype=torch.bool)

    def test_variants_share_initial_state_with_full_encoder(self):
        expected = self.full.state_dict()
        for cross_assets_first, encoder in self.variants.items():
            with self.subTest(cross_assets_first=cross_assets_first):
                actual = encoder.state_dict()
                self.assertEqual(list(expected), list(actual))
                for name, value in actual.items():
                    torch.testing.assert_close(value, expected[name], atol=0, rtol=0)

    @torch.no_grad() if HAS_TORCH else lambda test: test
    def test_only_final_patch_supplies_pool_tokens(self):
        self.observed[0, -self.cfg.patch:] = False
        full = _encode_market(self.full, self.returns, self.observed)
        self.assertGreater(float(full[0].norm()), 0)
        for cross_assets_first, encoder in self.variants.items():
            with self.subTest(cross_assets_first=cross_assets_first):
                z = _encode_market(encoder, self.returns, self.observed)
                self.assertEqual(z.shape, (2, self.cfg.latents, self.cfg.width))
                torch.testing.assert_close(z[0], torch.zeros_like(z[0]), atol=0, rtol=0)
                self.assertGreater(float(z[1].norm()), 0)

    @torch.no_grad() if HAS_TORCH else lambda test: test
    def test_only_cross_assets_first_can_carry_an_earlier_only_asset_into_the_final_patch(self):
        self.observed[:, -self.cfg.patch:, 0] = False
        changed = self.returns.clone()
        changed[:, :-self.cfg.patch, 0] += 5
        for cross_assets_first, encoder in self.variants.items():
            with self.subTest(cross_assets_first=cross_assets_first):
                original = _encode_market(encoder, self.returns, self.observed)
                modified = _encode_market(encoder, changed, self.observed)
                if cross_assets_first:
                    self.assertGreater(float((original - modified).abs().max()), 1e-5)
                else:
                    torch.testing.assert_close(original, modified, atol=1e-6, rtol=1e-6)

    @torch.no_grad() if HAS_TORCH else lambda test: test
    def test_global_asset_permutation_preserves_tokens_with_partial_observations(self):
        self.observed[0, :self.cfg.patch] = False
        self.observed[0, 3:9, 1] = False
        self.observed[1, :, 2] = False
        order = torch.tensor([2, 0, 3, 1])
        for cross_assets_first, encoder in self.variants.items():
            with self.subTest(cross_assets_first=cross_assets_first):
                z = _encode_market(encoder, self.returns, self.observed)
                permuted = _encode_market(encoder, self.returns[:, :, order], self.observed[:, :, order])
                self.assertGreater(float(z.norm(dim=(1, 2)).min()), 0)
                torch.testing.assert_close(z, permuted, atol=1e-5, rtol=1e-5)

    def test_hidden_and_nonfinite_cells_have_no_path_to_output(self):
        market = self.returns.unsqueeze(-1)
        observed = self.observed.unsqueeze(-1)
        alpha = self.returns.flip(-1)
        alpha_observed = self.observed.clone()
        observed[:, 2:8, 1] = False
        alpha_observed[:, 4:, 2] = False
        observed[1] = False
        alpha_observed[1] = False
        observed[0, -1, 0] = False
        alpha_observed[0, -1, 3] = False

        changed_market = market.masked_fill(~observed, 1e6)
        changed_alpha = alpha.masked_fill(~alpha_observed, -1e6)
        changed_observed = observed.clone()
        changed_alpha_observed = alpha_observed.clone()
        changed_market[0, -1, 0] = float("nan")
        changed_alpha[0, -1, 3] = float("inf")
        changed_observed[0, -1, 0] = True
        changed_alpha_observed[0, -1, 3] = True
        changed_market.requires_grad_()
        changed_alpha.requires_grad_()

        for cross_assets_first, encoder in self.variants.items():
            with self.subTest(cross_assets_first=cross_assets_first):
                expected = encoder(market, observed, alpha, alpha_observed)
                actual = encoder(changed_market, changed_observed, changed_alpha, changed_alpha_observed)
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                torch.testing.assert_close(actual[1], torch.zeros_like(actual[1]), atol=0, rtol=0)
                gradients = torch.autograd.grad(actual[0, 0, 0], (changed_market, changed_alpha))
                for gradient, mask in zip(gradients, (observed, alpha_observed)):
                    torch.testing.assert_close(gradient[~mask], torch.zeros_like(gradient[~mask]), atol=0, rtol=0)
                    self.assertGreater(float(gradient[mask].norm()), 0)


@unittest.skipUnless(HAS_TORCH, "torch not installed: market panel encoder properties UNTESTED")
class MarketPanelEncoderTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)
        self.cfg = EncoderConfig(
            n_features=1, window=12, patch=4, width=16, heads=2, temporal_layers=1, latents=4,
        )
        generator = torch.Generator().manual_seed(43)
        self.returns = torch.randn(2, self.cfg.window, 5, generator=generator)
        self.observed = torch.ones_like(self.returns, dtype=torch.bool)

    def test_all_four_ablation_arms_are_permutation_padding_and_nan_invariant(self):
        order = torch.tensor([3, 1, 4, 0, 2])
        for cs_norm in (False, True):
            for bilinear in (False, True):
                with self.subTest(cs_norm=cs_norm, bilinear=bilinear):
                    torch.manual_seed(29)
                    encoder = MarketPanelEncoder(self.cfg, cs_norm=cs_norm, bilinear_temporal=bilinear).eval()
                    obs = self.observed.clone()
                    obs[0, 1:5, 2] = False
                    z = _encode_market(encoder, self.returns, obs)
                    perm_z = _encode_market(encoder, self.returns[:, :, order], obs[:, :, order])
                    torch.testing.assert_close(z, perm_z, atol=1e-5, rtol=1e-5)

                    padded_ret = torch.cat((self.returns, torch.full((2, self.cfg.window, 2), 1e6)), dim=2)
                    padded_obs = torch.cat((obs, torch.zeros((2, self.cfg.window, 2), dtype=torch.bool)), dim=2)
                    torch.testing.assert_close(z, _encode_market(encoder, padded_ret, padded_obs), atol=1e-5, rtol=1e-5)

                    nan_ret = self.returns.clone()
                    nan_ret[~obs] = float("nan")
                    nan_ret.requires_grad_()
                    out = _encode_market(encoder, nan_ret, obs)
                    torch.testing.assert_close(out, z, atol=0, rtol=0)
                    grad = torch.autograd.grad(out.sum(), nan_ret)[0]
                    torch.testing.assert_close(grad[~obs], torch.zeros_like(grad[~obs]), atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()
