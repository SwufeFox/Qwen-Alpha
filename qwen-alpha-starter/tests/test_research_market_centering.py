from __future__ import annotations

import unittest

import numpy as np

from qwen_alpha.research_market_centering import _recent, _shift


class MarketCenteringTests(unittest.TestCase):
    def test_recent_centering_uses_only_visible_recent_assets(self):
        values = np.arange(40, dtype=np.float64).reshape(10, 4)
        visible = np.ones_like(values, dtype=bool)
        visible[-2, 0] = False
        contaminated = values.copy()
        contaminated[:-5] += 100
        contaminated[-2, 0] = np.nan
        centered, recent = _recent(values, visible, centered=True)
        altered, altered_recent = _recent(contaminated, visible, centered=True)
        np.testing.assert_array_equal(recent, altered_recent)
        np.testing.assert_array_equal(centered, altered)
        np.testing.assert_array_equal(centered.sum(axis=1), 0)
        self.assertFalse(recent[:-5].any())

    def test_common_shift_is_removed_only_when_all_visible_assets_receive_it(self):
        values = np.arange(40, dtype=np.float64).reshape(10, 4)
        visible = np.ones_like(values, dtype=bool)
        weights = np.array([1, 2, 4, 2, 1]) / 10
        moved, mask = _shift(values, visible, 0.5, weights)
        original = _recent(values, visible, centered=True)[0]
        np.testing.assert_allclose(_recent(moved, mask, centered=True)[0], original, rtol=0, atol=1e-14)
        visible[0, 0] = False
        moved, mask = _shift(values, visible, 0.5, weights)
        self.assertGreater(np.abs(_recent(moved, mask, centered=True)[0] - original).max(), 0.1)


if __name__ == "__main__":
    unittest.main()
