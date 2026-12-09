"""Regression tests for waterline support and original-image boundaries."""

import unittest

import numpy as np

from liquid_level.inference import Pour, STABLE_FRAMES, waterline


class WaterlineTests(unittest.TestCase):
    def test_largest_component_ignores_small_disconnected_reflection(self):
        mask = np.zeros((300, 150), dtype=np.uint8)
        mask[170:250, 25:125] = 1
        mask[30:32, 60:80] = 1
        self.assertEqual(waterline(mask), 170)

    def test_jagged_edge_does_not_supply_a_coherent_waterline(self):
        mask = np.zeros((300, 150), dtype=np.uint8)
        mask[8:250, 50:76] = 1
        mask[86:250, 76:100] = 1
        self.assertIsNone(waterline(mask))

    def test_waterline_just_above_rim_is_invalid_before_rounding(self):
        image = np.zeros((720, 1280, 3), dtype=np.uint8)
        glass = np.zeros(image.shape[:2], dtype=np.uint8)
        glass[194:594, 398:569] = 1
        liquid = np.zeros((300, 150), dtype=np.uint8)
        liquid[7:280, 50:100] = 1
        pour = Pour(lambda _: glass, lambda _: liquid)
        for _ in range(STABLE_FRAMES):
            result, _ = pour.analyze(image)
        self.assertEqual(result["status"], "unavailable")
        self.assertEqual(result["reason"], "Waterline falls outside the glass")
        self.assertIsNone(result["fill_pct"])


if __name__ == "__main__":
    unittest.main()
