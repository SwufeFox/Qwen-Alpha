from types import SimpleNamespace
import unittest

import numpy as np

from qwen_alpha.market import FEATURES
from qwen_alpha.research_h10 import _daily_features


class DollarReleaseTiming(unittest.TestCase):
    def setUp(self):
        self.dates = np.arange(np.datetime64("2023-12-25"), np.datetime64("2024-02-01"))
        clock = self.dates.astype("datetime64[s]") + np.timedelta64(2, "h")
        close = np.exp(np.arange(len(self.dates))[:, None] * np.array([0.01, 0.02, 0.03]))
        close[:, 2] = np.nan
        market = np.zeros((len(self.dates), 3, len(FEATURES)), dtype=np.float32)
        market[:, :, FEATURES.index("r5")] = [0.1, 0.3, 99.0]
        masks = np.ones_like(market, dtype=bool)
        masks[:, 2] = False
        self.panel = SimpleNamespace(dates=self.dates, decision_time=clock, close=close, market=market, observed=masks)
        self.releases = [
            {"week_start": week, "observation": observation, "available_at_utc": available, "value": value}
            for week, observation, available, value in (
                ("2023-12-25", "2023-12-29", "2024-01-03T05:00:00", 100.0),
                ("2024-01-01", "2024-01-05", "2024-01-09T05:00:00", 101.0),
                ("2024-01-08", "2024-01-12", "2024-01-17T05:00:00", 105.0),
                ("2024-01-15", "2024-01-19", "2024-01-23T05:00:00", 106.0),
            )
        ]

    def test_delayed_release_enters_only_at_the_next_eligible_decision(self):
        features, release, counts, _ = _daily_features(self.panel, self.releases, 2, 10)
        earlier, later = np.searchsorted(self.dates, np.array(["2024-01-17", "2024-01-18"], dtype="datetime64[D]"))
        np.testing.assert_array_equal(release[[earlier, later]], [1, 2])
        np.testing.assert_array_equal(counts[[earlier, later]], [[2, 2], [2, 2]])
        np.testing.assert_allclose(features[earlier], [0.2, 0.1, 0.105, np.log(101 / 100)])
        np.testing.assert_allclose(features[later], [0.2, 0.1, 0.105, np.log(105 / 101)])

    def test_missing_week_does_not_join_nonadjacent_releases(self):
        features, _, _, reasons = _daily_features(self.panel, self.releases[:2] + self.releases[3:], 2, 10)
        day = np.searchsorted(self.dates, np.datetime64("2024-01-24"))
        self.assertEqual(reasons[day], "unavailable_or_nonadjacent_release")
        self.assertTrue(np.isnan(features[day]).all())


if __name__ == "__main__":
    unittest.main()
