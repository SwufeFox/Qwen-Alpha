import csv
import hashlib
import json
import unittest
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from qwen_alpha.data import eligible_train_indices
from qwen_alpha.market import FEATURES, prepare_market


class MarketPipelineTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.prices = self.root / "prices.csv"
        self.universe = self.root / "universe.csv"
        self.assets = ("A", "B", "C", "D", "E")

    def write_rows(self, path, fields, rows):
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(fields)
            writer.writerows(rows)

    def write_prices(self, revision=250):
        changes = {
            "2024-01-31": (125, 100, 120, 100, 100),
            "2024-02-01": (100, 120, 144, 160, 180),
            "2024-02-02": (110, 132, 150, 180, 200),
            "2024-02-07": (220, 264, 150, "", 900),
        }
        rows = []
        for offset in range(41):
            endpoint = (date(2024, 1, 1) + timedelta(days=offset)).isoformat()
            for asset, price in zip(self.assets, changes.get(endpoint, (100,) * 5)):
                available = f"{endpoint}T05:00:00Z"
                if (asset, endpoint) == ("C", "2024-02-02"):
                    available = "2024-02-08T03:00:00.000000001Z"
                rows.append((asset, endpoint, available, price))
        rows.extend([
            ("A", "2024-01-30T19:00:00-05:00", "2024-02-01T01:00:00.000000001-05:00", revision),
            ("B", "2024-02-02", "2024-02-09T05:00:00Z", 600),
            ("A", "2024-02-07", "2024-02-07T07:00:00Z", 11),
        ])
        self.write_rows(self.prices, ("asset", "interval_end", "available_at", "price"), reversed(rows))

    def write_universe(self):
        rows = [(asset, "2024-01-01", "2024-01-01T00:00:00Z", True) for asset in self.assets[:-1]]
        rows.extend([
            ("D", "2024-02-01", "2024-02-02T06:00:00.100Z", False),
            ("E", "2024-02-02", "2024-01-20T00:00:00Z", True),
            ("E", "2024-02-02", "2024-02-04T06:00:00Z", False),
            ("E", "2024-01-30", "2024-02-05T00:00:00Z", True),
        ])
        self.write_rows(self.universe, ("asset", "effective_date", "available_at", "eligible"), reversed(rows))

    def prepare(self, **overrides):
        options = dict(cache=self.root, data_csv=self.prices, universe_csv=self.universe,
                       assets=self.assets, start="2024-02-01", end="2024-02-10",
                       decision_hour=6, snapshot_lag_hours=6, window=3, min_assets=3)
        return prepare_market(**(options | overrides))

    def test_causal_features_stay_frozen_and_membership_revisions_apply_as_of(self):
        self.write_prices()
        self.write_universe()
        result = self.prepare(include_close=True)
        self.assertEqual(result.dates.dtype, np.dtype("datetime64[D]"))
        self.assertEqual(result.decision_time.dtype, np.dtype("datetime64[s]"))
        self.assertEqual(result.market.dtype, np.dtype("float32"))
        self.assertEqual(result.alpha.dtype, np.dtype("float32"))
        self.assertEqual(result.observed.dtype, np.dtype("bool"))
        self.assertEqual(result.alpha_observed.dtype, np.dtype("bool"))
        self.assertEqual(result.market.shape, (11, 5, len(FEATURES)))
        np.testing.assert_array_equal(result.dates[:3], np.array([
            "2024-01-30", "2024-01-31", "2024-02-01"
        ], dtype="datetime64[D]"))
        signal = result.window - 1
        np.testing.assert_array_equal(result.close[signal, :4], [100, 120, 144, 160])
        self.assertTrue(np.isnan(result.close[signal, 4]))
        self.assertTrue(np.isnan(result.close[signal + 1, 2]))
        returns = np.log([0.8, 1.2, 1.2, 1.6])
        expected = [returns[0], 0, 0, np.std([0] * 18 + [np.log(1.25), returns[0]]),
                    -.2, returns.mean(), returns[0] - returns.mean(), 0]
        np.testing.assert_allclose(result.market[signal, 0], expected, atol=1e-7)
        self.assertTrue(np.all(result.observed[signal, :4]))
        self.assertFalse(result.observed[signal, 4].any())
        np.testing.assert_allclose(result.market[signal, :4, 7], [0, .5, .5, 1])
        self.assertTrue(result.observed[signal + 1, 3, 0])
        self.assertFalse(result.observed[signal + 2, 3].any())
        self.assertTrue(result.observed[signal + 1, 4, 0])
        self.assertTrue(result.observed[signal + 2, 4, 0])
        self.assertFalse(result.observed[signal + 3:signal + 5, 4].any())
        self.assertFalse(result.observed[signal + 1, 2, 0])
        self.assertTrue(result.observed[signal + 1, 2, 5])
        self.assertAlmostEqual(float(result.market[signal + 1, 0, 4]), 110 / 250 - 1)
        self.assertTrue(np.all(result.market[~result.observed] == 0))
        self.assertTrue(np.all(result.alpha[~result.alpha_observed] == 0))

        self.write_prices(revision=500)
        revised = self.prepare(include_close=True)
        for field in ("market", "observed", "alpha", "alpha_observed", "close"):
            np.testing.assert_array_equal(getattr(result, field)[:signal + 1],
                                          getattr(revised, field)[:signal + 1])
        self.assertAlmostEqual(float(revised.market[signal + 1, 0, 4]), 110 / 500 - 1)

    def test_target_uses_first_price_ties_and_both_endpoint_publication_times(self):
        self.write_prices()
        self.write_universe()
        result = self.prepare()
        family = next(i for i, factor in enumerate(result.candidates) if factor.name == "momentum_5")
        signal = result.window - 1
        samples = result.samples
        selected = (samples.day == signal) & (samples.factor == family)
        self.assertEqual(np.count_nonzero(selected), 1)
        row = np.flatnonzero(selected)[0]
        np.testing.assert_allclose(result.alpha[signal, :4, family], [0, 1/3, 2/3, 1])
        self.assertAlmostEqual(float(samples.target[row]), -np.sqrt(3) / 2)
        self.assertEqual(samples.target.dtype, np.dtype("float32"))
        self.assertEqual(int(samples.asset_count[row]), 3)
        self.assertEqual(samples.label_end[row], np.datetime64("2024-02-07T00:00:00", "s"))
        self.assertEqual(samples.label_available[row], np.datetime64("2024-02-08T03:00:01", "s"))
        for boundary, should_include in [("2024-02-08T03:00:01", False), ("2024-02-08T03:00:02", True)]:
            selected = eligible_train_indices(
                result.decision_time[samples.day].astype(np.int64), samples.label_end.astype(np.int64),
                np.datetime64(boundary, "s").astype(np.int64),
                label_available_time=samples.label_available.astype(np.int64),
            )
            self.assertEqual(row in selected, should_include)
        totals = result.manifest["labels"]["per_candidate"][family]
        self.assertEqual(totals["missing_exit_only"], 1)
        self.assertEqual(totals["invalid_constant_input"], 2)
        self.assertNotIn(signal + 1, samples.day)
        self.assertNotIn(signal + 2, samples.day)
        self.assertEqual(list(zip(samples.day, samples.factor)), sorted(zip(samples.day, samples.factor)))
        self.assertTrue(np.all(samples.day >= signal))
        self.assertTrue(np.all(samples.label_end < np.datetime64("2024-02-10")))
        insufficient = self.prepare(min_assets=4)
        self.assertFalse(np.any((insufficient.samples.day == signal) & (insufficient.samples.factor == family)))

    def test_raw_bound_excludes_exit_and_provenance_is_stable(self):
        self.write_prices()
        self.write_universe()
        result = self.prepare()
        shorter = self.prepare(end="2024-02-07")
        self.assertFalse(len(shorter.samples.day))
        self.assertEqual(shorter.dates[-1], np.datetime64("2024-02-06"))
        self.assertEqual(shorter.manifest["labels"]["dates_outside_source_bound"], 6)
        np.testing.assert_array_equal(shorter.market, result.market[:len(shorter.dates)])
        self.assertEqual(shorter.manifest["source"], result.manifest["source"])
        self.assertEqual(json.loads(json.dumps(result.manifest)), result.manifest)
        self.assertGreaterEqual(len(result.candidates), 6)
        self.assertGreaterEqual(len({candidate.family for candidate in result.candidates}), 4)
        descriptor_shape = result.candidates[0].descriptor.shape
        self.assertGreater(descriptor_shape[0], 0)
        for candidate in result.candidates:
            self.assertEqual(candidate.descriptor.shape, descriptor_shape)
            self.assertEqual(candidate.descriptor.dtype, np.dtype("float32"))
        for source, path in [(result.manifest["source"]["files"][0], self.prices),
                             (result.manifest["source"]["universe"], self.universe)]:
            self.assertEqual(source["sha256"], hashlib.sha256(path.read_bytes()).hexdigest())

    def test_public_snapshot_interval_start_mapping_and_assumed_publication_lag(self):
        revision = "f1a36afb962731c387bb03982758ab0103063da5"
        cached = self.root / f"coinmetrics-{revision}"
        cached.mkdir()
        (cached / "btc.csv").write_bytes(b"time,PriceUSD\n2024-01-30,100\n2024-01-31,200\n")
        options = dict(data_csv=None, universe_csv=None, assets=("btc",), window=1)
        result = self.prepare(**options)
        self.assertAlmostEqual(float(result.market[0, 0, 0]), np.log(2))
        self.assertTrue(result.observed[0, 0, 0])
        self.assertFalse(result.observed[0, 0, 7])
        delayed = self.prepare(snapshot_lag_hours=7, **options)
        self.assertFalse(delayed.observed[0, 0, 0])
        source = result.manifest["source"]
        self.assertEqual(source["revision"], revision)
        self.assertEqual(source["license"], "CC BY-NC 4.0")
        self.assertEqual(source["files"][0]["sha256"], hashlib.sha256((cached / "btc.csv").read_bytes()).hexdigest())
        self.assertEqual(source["universe"]["kind"], "fixed_convenience_universe")
        (cached / "btc.csv").write_bytes(b"time,ReferenceRateUSD\n2024-02-01,200\n")
        with self.assertRaisesRegex(ValueError, r"btc\.csv.*missing CSV columns PriceUSD"):
            self.prepare(**options)


if __name__ == "__main__":
    unittest.main()
