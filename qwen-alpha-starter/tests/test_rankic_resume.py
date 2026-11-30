import copy
from dataclasses import replace
import importlib.util
import itertools
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from qwen_alpha.rankic_data import Fold

HAS_TORCH = importlib.util.find_spec("torch") is not None
if HAS_TORCH:
    import torch
    from torch import nn
    from torch.nn import functional as F

    from qwen_alpha import rankic_fit

    class TinyReadout(nn.Module):
        def __init__(self):
            super().__init__()
            self.projector = nn.Linear(2, 3)
            self.head = nn.Linear(3, 1)

        def forward(self, features):
            hidden = F.dropout(self.projector(features), p=0.25, training=self.training)
            values = self.head(hidden)
            values = values + 0.01 * torch.rand_like(values) + 0.05 * random.random()
            # Tie validation scores while keeping forward predictions sensitive to the fitted weights.
            return values.masked_fill(features[:, :1] > 10, 0.125)


class Interrupted(RuntimeError):
    pass


@unittest.skipUnless(HAS_TORCH, "torch not installed: fit resume UNTESTED")
class RankICResumeTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.fold = Fold("synthetic", np.arange(7), {
            "seen": np.arange(7, 11), "unseen": np.arange(11, 15),
        })
        samples = SimpleNamespace(day=np.arange(15) // 2, factor=np.arange(15) % 2,
                                  target=np.linspace(-0.5, 0.5, 15, dtype=np.float32))
        self.inputs = SimpleNamespace(data=SimpleNamespace(samples=samples, manifest={"fixture": 1}),
                                      normalization={"mean": [0.0], "std": [1.0]})
        self.config = {"training": {"epochs": 4, "patience": 1, "batch_size": 3,
                                    "learning_rate": 0.003, "projector_lr": 0.007,
                                    "weight_decay": 0.01, "huber_delta": 0.1,
                                    "save_checkpoints": True}}
        self.features = torch.arange(30, dtype=torch.float32).reshape(15, 2) / 32
        self.features[7:11, 0] = 99
        builder = patch.object(rankic_fit, "build_model", side_effect=self.build_model)
        builder.start()
        self.addCleanup(builder.stop)
        self.addCleanup(random.setstate, random.getstate())
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())

    def build_model(self, name, view, inputs, config, device):
        def batches(rows, batch_device):
            return {"features": self.features[rows].to(batch_device)}

        return TinyReadout().to(device), batches, 3

    def fit(self, directory, *, checkpoint_key="tiny-cpu", check_budget=lambda: None,
            config=None, fold=None):
        directory.mkdir(exist_ok=True)
        return rankic_fit.fit(("numeric_mlp", "joint"), self.inputs, fold or self.fold,
                              config or self.config, 11, torch.device("cpu"), "validation",
                              directory, check_budget, checkpoint_key=checkpoint_key,
                              checkpoint_every=2)

    def assert_predictions_equal(self, expected, actual):
        self.assertEqual(list(expected), list(actual))
        for scope in expected:
            np.testing.assert_array_equal(expected[scope], actual[scope])

    def assert_trainable_equal(self, expected_dir, actual_dir):
        expected = torch.load(expected_dir / "trainable.pt", weights_only=True)
        actual = torch.load(actual_dir / "trainable.pt", weights_only=True)
        for key in ("normalization", "seed", "fold", "method", "epoch"):
            self.assertEqual(expected[key], actual[key])
        self.assertEqual(expected["state_dict"].keys(), actual["state_dict"].keys())
        for name, value in expected["state_dict"].items():
            torch.testing.assert_close(value, actual["state_dict"][name], rtol=0, atol=0)

    def test_resume_matches_uninterrupted_fit_and_restores_best_epoch(self):
        reference = self.root / "uninterrupted"
        random.seed(21)
        expected, expected_details = self.fit(reference, checkpoint_key=None)
        self.assertFalse((reference / "resume.pt").exists())
        self.assertEqual(expected_details["selected_epoch"], 1)
        self.assertEqual(len(expected_details["epoch_history"]), 2)

        first_epoch = self.root / "one-epoch"
        one_epoch_config = copy.deepcopy(self.config)
        one_epoch_config["training"]["epochs"] = 1
        random.seed(21)
        self.fit(first_epoch, checkpoint_key=None, config=one_epoch_config)
        self.assert_trainable_equal(first_epoch, reference)

        for stop, status, epoch, position in (
            (3, "training", 1, 6),       # Mid-epoch, after two AdamW updates.
            (5, "training", 1, 7),       # Partway through validation.
            (6, "training", 2, 0),       # At the start of the next epoch.
            (13, "evaluating", None, None),  # Partway through final evaluation.
        ):
            with self.subTest(stop=stop):
                calls = itertools.count(1)

                def check_budget():
                    if next(calls) == stop:
                        raise Interrupted

                run = self.root / f"interrupted-{stop}"
                random.seed(21)
                with self.assertRaises(Interrupted):
                    self.fit(run, check_budget=check_budget)
                checkpoint = torch.load(run / "resume.pt", map_location="cpu", weights_only=False)
                self.assertEqual(checkpoint["status"], status)
                self.assertEqual(checkpoint.get("epoch"), epoch)
                self.assertEqual(checkpoint.get("position"), position)
                self.assertIsNone(checkpoint["identity"]["scheduler"])
                self.assertIsNone(checkpoint["identity"]["grad_scaler"])

                with patch.object(rankic_fit, "build_model", side_effect=AssertionError("rebuilt model")):
                    with self.assertRaisesRegex(ValueError, "identity mismatch"):
                        self.fit(run, checkpoint_key="changed")
                    with self.assertRaisesRegex(ValueError, "identity mismatch"):
                        self.fit(run, fold=replace(self.fold, train=self.fold.train[::-1]))

                random.seed(34)
                torch.manual_seed(89)
                actual, details = self.fit(run)
                self.assert_predictions_equal(expected, actual)
                self.assertEqual(expected_details["epoch_history"], details["epoch_history"])
                self.assertEqual(expected_details["selected_epoch"], details["selected_epoch"])
                self.assertGreaterEqual(details["train_seconds"], checkpoint["train_seconds"])
                self.assertGreaterEqual(details["elapsed_seconds"], checkpoint["elapsed_seconds"])
                self.assert_trainable_equal(reference, run)

                with patch.object(rankic_fit, "build_model", side_effect=AssertionError("rebuilt model")):
                    cached, cached_details = self.fit(run)
                self.assert_predictions_equal(actual, cached)
                self.assertEqual(details, cached_details)


if __name__ == "__main__":
    unittest.main()