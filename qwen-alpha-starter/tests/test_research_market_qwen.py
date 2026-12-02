import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from qwen_alpha.research_market_qwen import (
    ALL_ARMS,
    QUESTIONS,
    SCALES,
    _cosine_lr,
    _fit_weighted_ridge,
    _predict_ridge,
    _schedule_batches,
    evaluate_market_qwen,
    question_labels,
)

HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_TRANSFORMERS = importlib.util.find_spec("transformers") is not None
if HAS_TORCH:
    import torch
    from qwen_alpha.research_market_qwen import _build_numeric_readout, _cached_tokens, _fit_and_predict


class MarketQwenMetrics(unittest.TestCase):
    def test_question_labels_invariance_under_earlier_patch_permutation(self):
        rng = np.random.default_rng(174)
        returns = rng.normal(0.0, 0.03, size=(60, 20))
        observed = np.ones_like(returns, dtype=bool)
        base_labels, base_count = question_labels(returns, observed, 16)
        self.assertEqual(base_count, 20)
        order = rng.permutation(20)
        shuffled = returns.copy()
        shuffled[-10:-5, :] = returns[-10:-5, order]
        perm_labels, perm_count = question_labels(shuffled, observed, 16)
        self.assertEqual(perm_count, 20)
        self.assertNotAlmostEqual(base_labels[0], perm_labels[0])
        self.assertEqual(base_labels[1], perm_labels[1])
        self.assertEqual(base_labels[2], perm_labels[2])

    def test_paired_schedule_and_cosine_lr(self):
        batches = _schedule_batches(16, 4, updates=10, batch_days=4, seed=11)
        self.assertEqual(len(batches), 10)
        for days, draws in batches:
            self.assertEqual(len(set(days.tolist())), 4)
            self.assertTrue(np.all((draws >= 1) & (draws <= 4)))
        self.assertAlmostEqual(_cosine_lr(0, 20, 4, 1e-3, 0.1), 2.5e-4)
        self.assertAlmostEqual(_cosine_lr(3, 20, 4, 1e-3, 0.1), 1e-3)
        self.assertAlmostEqual(_cosine_lr(20, 20, 4, 1e-3, 0.1), 1e-4)

    def test_weighted_ridge_and_evaluation_roundtrip(self):
        rng = np.random.default_rng(174)
        feats = rng.normal(size=(24, 3, 6))
        true_w = np.array([0.4, -0.3, 0.2, 0.0, 0.1, -0.1])
        targets = feats @ true_w
        fit = _fit_weighted_ridge(feats, targets, float(np.median(targets[:, 0])), 0.1, 1e-8, 0.5)
        pred = _predict_ridge(feats, [fit])[..., 0]
        self.assertLess(np.abs(pred - targets).mean(), np.abs(targets - np.median(targets[:, 0])).mean())

        protocol = {
            "price_config": {"split": {"validation_starts": ["2023-01-01", "2024-01-01"], "test_start": "2025-08-01"}},
            "intervention": {"permutations_per_date": 2},
            "inference": {"block_length": 3, "replicates": 20, "seed": 1729, "min_blocks": 4},
            "gates": {"min_mae_improvement_vs_median": 0.05},
        }
        arms = ("ridge", "numeric", "random_native", "pretrained_native", "pretrained_global_rms", "pretrained_token_rms")
        rows = []
        for fold, prefix in (("2023-01-01", "2023-01-"), ("2024-01-01", "2024-01-")):
            for day_i in range(1, 11):
                day = f"{prefix}{day_i:02d}"
                base_targets = [0.2 * np.sin(day_i), 0.6, 0.05]
                for draw in range(-1, 2):
                    for q_idx, q in enumerate(QUESTIONS):
                        t = base_targets[q_idx] if q != "rotation" or draw == -1 else (0.25 if draw == 0 else -0.25)
                        row = {"fold": fold, "date": day, "permutation": draw, "assets": 20,
                               "question": q, "target": t, "median": 0.0 if q == "rotation" else 0.5}
                        for arm in arms:
                            noise = 0.02 if arm.startswith("pretrained") else 0.08
                            row[arm] = t + noise * (1 if draw == -1 else -1)
                        rows.append(row)
        summary = evaluate_market_qwen(rows, protocol, arms=arms)
        encoded = json.dumps(summary, allow_nan=False)
        self.assertIn("pretrained_vs_random_native", summary["contrasts"]["rotation"])
        self.assertIn("pretrained_global_rms_vs_native", summary["contrasts"]["breadth"])
        self.assertTrue(summary["metrics"]["rotation"]["pretrained_native"]["gates"]["overall"])
        self.assertIsInstance(encoded, str)


@unittest.skipUnless(HAS_TORCH, "torch not installed: market Qwen readout properties UNTESTED")
class MarketQwenNeuralProperties(unittest.TestCase):
    def setUp(self):
        previous = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, previous)
        torch.set_num_threads(2)

    def test_routed_attention_ignores_the_inaccessible_segment(self):
        tokens = torch.randn(3, 8, 16)
        altered_full = tokens.clone()
        altered_full[:, :4] += 3 * torch.randn_like(tokens[:, :4])
        altered_recent = tokens.clone()
        altered_recent[:, 4:] += 3 * torch.randn_like(tokens[:, 4:])
        mask = [[False] * 4 + [True] * 4] + [[True] * 4 + [False] * 4] * 2
        model = _build_numeric_readout(16, segment_mask=mask).eval()
        with torch.inference_mode():
            result = model(tokens)
            full_changed = model(altered_full)
            recent_changed = model(altered_recent)
            reordered = model(tokens, question_order=(2, 0, 1))
        self.assertTrue(torch.equal(result[:, 1:], full_changed[:, 1:]))
        self.assertTrue(torch.equal(result[:, 0], recent_changed[:, 0]))
        self.assertGreater(float((full_changed[:, 0] - result[:, 0]).abs().max()), 1e-5)
        self.assertGreater(float((recent_changed[:, 1:] - result[:, 1:]).abs().max()), 1e-5)
        torch.testing.assert_close(reordered, result[:, [2, 0, 1]], rtol=0, atol=1e-6)

    def test_token_cache_reopens_with_weights_only_loader(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "tokens.pt"
            identity = {"device": {"torch": str(torch.__version__)}, "weights_sha256": "fixture"}
            tokens = torch.arange(6).reshape(1, 2, 3)
            _cached_tokens(path, identity, lambda: (tokens,))

            def unexpected_build():
                self.fail("A matching cache should reuse its stored market tokens")

            actual, = _cached_tokens(path, identity, unexpected_build)
            torch.testing.assert_close(actual, tokens)
            with self.assertRaisesRegex(ValueError, "identity mismatch"):
                _cached_tokens(path, {**identity, "weights_sha256": "other"}, unexpected_build)

    def test_numeric_query_block_fits_synthetic_tokens(self):
        torch.manual_seed(11)
        train_z = torch.randn(16, 3, 8, 16)
        # Distinct functions of z for the three questions with earlier-patch invariance on q=1,2.
        rot = torch.tanh(train_z.mean(dim=2)[..., 0]).numpy()
        breadth = torch.sigmoid(train_z[:, :1].mean(dim=2)[..., 1]).expand(-1, 3).numpy()
        disp = (0.05 + 0.02 * torch.sigmoid(train_z[:, :1].mean(dim=2)[..., 2])).expand(-1, 3).numpy()
        train_y = np.stack((rot, breadth, disp), axis=-1)
        model = _build_numeric_readout(16, heads=4)
        schedule = _schedule_batches(16, 2, updates=24, batch_days=4, seed=11)
        settings = {"weight_decay": 0.05, "warmup_steps": 4, "min_lr_ratio": 0.1,
                    "huber_delta": 1.0, "grad_clip": 1.0, "microbatch_panels": 4, "inference_batch_panels": 8}
        pred, details = _fit_and_predict(model, train_z, train_y, train_z.flatten(0, 1),
                                         lr=5e-3, settings=settings, schedule=schedule, check_budget=lambda: None)
        self.assertEqual(pred.shape, (48, 3))
        self.assertTrue(np.isfinite(pred).all())
        self.assertLess(details["final_loss"], details["initial_loss"])

    @unittest.skipUnless(HAS_TRANSFORMERS and importlib.util.find_spec("peft") is not None,
                         "transformers or peft missing: matched LoRA initialization UNTESTED")
    def test_lora_keeps_matched_interface_initialization(self):
        from qwen_alpha.backbone import tiny_random_qwen
        from qwen_alpha.research_market_qwen import _build_qwen_readout

        encoded = {"input_ids": torch.tensor([[1, 2], [3, 4], [5, 6]]),
                   "attention_mask": torch.ones(3, 2)}
        adapter = {"rank": 2, "alpha": 4, "dropout": 0.1, "targets": ["q_proj", "v_proj"]}
        frozen, adapted = tiny_random_qwen()[0], tiny_random_qwen()[0]
        torch.manual_seed(11)
        first = _build_qwen_readout(frozen, encoded, 16, 24, "native")
        torch.manual_seed(11)
        second = _build_qwen_readout(adapted, encoded, 16, 24, "native", lora=adapter)
        params = dict(second.named_parameters())
        for name, value in first.named_parameters():
            if value.requires_grad:
                torch.testing.assert_close(value, params[name], rtol=0, atol=0)
        self.assertTrue(any(p.requires_grad and ".lora_" in name for name, p in second.named_parameters()))

    @unittest.skipUnless(HAS_TRANSFORMERS, "transformers missing: Qwen market readout UNTESTED")
    def test_qwen_readout_kv_cache_matches_direct_and_rms_scales(self):
        from qwen_alpha.backbone import tiny_random_qwen
        from qwen_alpha.research_market_qwen import _build_qwen_readout

        torch.manual_seed(11)
        backbone, _ = tiny_random_qwen()
        encoded = {
            "input_ids": torch.tensor([[1, 2, 3, 4], [5, 6, 0, 0], [7, 8, 9, 0]]),
            "attention_mask": torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0], [1, 1, 1, 0]]),
        }
        z = torch.randn(3, 6, 16)
        for scale in SCALES:
            with self.subTest(scale=scale):
                torch.manual_seed(11)
                model = _build_qwen_readout(backbone, encoded, width=16, projector_hidden=24, scale=scale)
                cal = model.calibrate(z)
                proj = model.project(z)
                proj_rms = float(proj.detach().float().square().mean(-1).sqrt().mean())
                if scale in {"global_rms", "token_rms"}:
                    self.assertAlmostEqual(proj_rms, cal["text_rms"], places=5)
                if scale == "token_rms":
                    per_tok = proj.float().square().mean(-1).sqrt()
                    torch.testing.assert_close(per_tok, torch.full_like(per_tok, cal["text_rms"]), atol=1e-5, rtol=1e-5)
                model.eval()
                direct = model(z)
                cached = model.predict_batch(z)
                torch.testing.assert_close(cached, direct, atol=1e-4, rtol=1e-4)

                # Verify gradients reach projector and head while backbone stays frozen.
                model.train()
                loss = model(z).square().mean()
                loss.backward()
                self.assertTrue(all(p.grad is None for p in backbone.parameters()))
                self.assertGreater(sum(float(p.grad.abs().sum()) for p in model.projector.parameters()), 0.0)
                self.assertGreater(float(model.head.weight.grad.abs().sum()), 0.0)


if __name__ == "__main__":
    unittest.main()
