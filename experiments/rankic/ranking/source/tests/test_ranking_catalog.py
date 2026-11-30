import csv
import hashlib
import json
import unittest
from dataclasses import fields
from copy import deepcopy
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from qwen_alpha.market import FEATURES, prepare_market
from qwen_alpha.ranking_catalog import extend_candidates
from qwen_alpha.ranking_study import _check_source


class RankingCatalogueTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        root = Path(folder.name)
        path = root / "prices.csv"
        assets = ("A", "B", "C", "D", "E")
        rng = np.random.default_rng(174)
        prices = 100 * np.exp(np.cumsum(rng.normal(0, 0.04, (85, len(assets))), axis=0))
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("asset", "interval_end", "available_at", "price"))
            for offset, closes in enumerate(prices):
                day = date(2024, 1, 1) + timedelta(days=offset)
                writer.writerows((asset, day, f"{day}T05:00:00Z", price)
                                 for asset, price in zip(assets, closes))
        options = dict(cache=root, data_csv=path, universe_csv=None, assets=assets,
                       start="2024-02-12", end="2024-03-26", decision_hour=6,
                       snapshot_lag_hours=6, window=21, min_assets=3)
        cls.base = prepare_market(**options)
        cls.extended = prepare_market(**options, extend_candidates=extend_candidates)
        cls.membership = np.ones(cls.base.market.shape[:2], dtype=bool)
        cls.factors = {c.name: i for i, c in enumerate(cls.extended.candidates)}

    def extend(self, market, observed, membership):
        return extend_candidates(market, observed, membership, self.base.candidates,
                                 self.base.alpha, self.base.alpha_observed)[1:]

    def test_prepare_preserves_original_signals_and_labels(self):
        base, extended = self.base, self.extended
        self.assertEqual(len(self.factors), len(extended.candidates))
        self.assertEqual(len(extended.candidates), 28)
        families = [candidate.family for candidate in extended.candidates]
        self.assertEqual(len(set(families)), 10)
        self.assertEqual(families.count("drawdown"), 3)
        for before, after in zip(base.candidates, extended.candidates):
            self.assertEqual((before.name, before.family, before.direction),
                             (after.name, after.family, after.direction))
        np.testing.assert_array_equal(extended.alpha[..., :6], base.alpha)
        np.testing.assert_array_equal(extended.alpha_observed[..., :6], base.alpha_observed)
        legacy = extended.samples.factor < 6
        for field in fields(base.samples):
            np.testing.assert_array_equal(getattr(extended.samples, field.name)[legacy],
                                          getattr(base.samples, field.name))
        self.assertGreater(len(extended.samples.day), len(base.samples.day))
        inventory = extended.manifest["factor_inventory"]
        self.assertEqual([entry["name"] for entry in inventory], list(self.factors))
        self.assertEqual([entry["name"] for entry in extended.manifest["labels"]["per_candidate"]],
                         list(self.factors))
        self.assertTrue(all(len(entry["descriptor"]) == len(extended.manifest["descriptor_fields"])
                            for entry in inventory))
        encoded = json.dumps(inventory, sort_keys=True, separators=(",", ":")).encode("utf-8")
        self.assertEqual(extended.manifest["factor_inventory_sha256"], hashlib.sha256(encoded).hexdigest())

    def test_study_accepts_extended_metadata_and_rejects_changed_original_coordinates(self):
        parent = self.base.manifest
        _check_source(self.extended, parent)
        changed_parent = deepcopy(parent)
        changed_parent["factor_inventory"][0]["descriptor"][0] += 1
        with self.assertRaisesRegex(ValueError, "Existing factor definition changed"):
            _check_source(self.extended, changed_parent)

    def test_future_changes_leave_past_ranks_and_masks_frozen(self):
        day = 26
        market = self.base.market.copy()
        observed = self.base.observed.copy()
        market[day:] *= -1
        observed[day + 1:, 0] = False
        ranks, masks = self.extend(market, observed, self.membership)
        np.testing.assert_array_equal(ranks[:day], self.extended.alpha[:day])
        np.testing.assert_array_equal(masks[:day], self.extended.alpha_observed[:day])
        factor = self.factors["daily_reversal"]
        self.assertFalse(np.array_equal(ranks[day, :, factor], self.extended.alpha[day, :, factor]))

    def test_strict_trailing_inputs_membership_and_division_floor(self):
        day = 24
        market, observed = self.base.market.copy(), self.base.observed.copy()
        membership = self.membership.copy()
        observed[day - 4, 0, FEATURES.index("r1")] = False
        market[day - 7, 1, FEATURES.index("r1")] = np.nan
        market[day, 2, FEATURES.index("vol20")] = 1e-13
        observed[day - 3, 2, FEATURES.index("drawdown20")] = False
        membership[day, 3] = False
        ranks, masks = self.extend(market, observed, membership)
        for asset, name in ((0, "low_volatility_5"), (1, "momentum_10"),
                            (2, "volatility_easing_5_20"), (2, "drawdown_recovery_5")):
            self.assertFalse(masks[day, asset, self.factors[name]])
            self.assertEqual(ranks[day, asset, self.factors[name]], 0)
        self.assertTrue(masks[day, 0, self.factors["daily_reversal"]])
        self.assertTrue(masks[day, 1, self.factors["low_volatility_5"]])
        self.assertTrue(masks[day + 1, 0, self.factors["low_volatility_5"]])
        self.assertFalse(masks[day, 3, 6:].any())
        self.assertFalse(masks[:19, :, self.factors["positive_days_20"]].any())

    def test_populated_window_scores_use_average_cross_sectional_ranks(self):
        day = 25
        trail = self.base.market[day - 19:day + 1].astype(np.float64)
        r1 = trail[..., FEATURES.index("r1")]
        market = trail[..., FEATURES.index("market_r1")]
        beta = np.array([np.cov(r1[:, i], market[:, i], ddof=0)[0, 1] / market[:, i].var()
                         for i in range(len(self.base.assets))])
        serial = np.array([np.corrcoef(asset[:-1], asset[1:])[0, 1] for asset in r1.T])
        for name, values in (("daily_reversal", -r1[-1]), ("momentum_10", r1[-10:].sum(axis=0)),
                             ("positive_days_20", (r1 > 0).mean(axis=0)),
                             ("low_market_beta_20", -beta), ("return_reversal_20", -serial)):
            with self.subTest(factor=name):
                lower = (values[:, None] > values).sum(axis=1)
                ties = (values[:, None] == values).sum(axis=1)
                expected = (lower + (ties - 1) / 2) / (len(values) - 1)
                factor = self.factors[name]
                self.assertTrue(self.extended.alpha_observed[day, :, factor].all())
                np.testing.assert_array_equal(self.extended.alpha[day, :, factor], expected.astype(np.float32))
