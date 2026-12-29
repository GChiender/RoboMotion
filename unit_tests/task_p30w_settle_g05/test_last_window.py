import unittest
from last_window import final_window, window


class PreviewTiming(unittest.TestCase):
    def test_only_near_deceleration(self):
        self.assertAlmostEqual(window, 0.31)
        for direction in [-1, 1]:
            self.assertTrue(final_window(1.0 * direction, 0.69 * direction))
            self.assertFalse(final_window(1.0 * direction, 0.65 * direction))
            self.assertFalse(final_window(1.0 * direction, 1.01 * direction))
            self.assertFalse(final_window(1.0 * direction, float("nan")))
