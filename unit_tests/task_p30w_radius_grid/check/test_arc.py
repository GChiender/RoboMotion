import math
import unittest

import numpy as np

from audit import circle, assess


class ArcTests(unittest.TestCase):
    @staticmethod
    def arc(radius=0.25, origin=(-11, 40), degrees=-150, offset=170):
        theta = np.radians(np.linspace(offset, offset + degrees, 301))
        xy = radius * np.column_stack([np.cos(theta), np.sin(theta)]) + origin
        return xy, np.angle(np.exp(1j * theta))

    def test_known_radius_and_both_directions(self):
        for degrees in (130, -155):
            for radius in (0.12, 1, 23):
                xy, h = self.arc(radius, degrees=degrees)
                r, rms, angle = circle(xy)
                self.assertAlmostEqual(r, radius, places=8)
                self.assertAlmostEqual(angle, degrees, places=7)
                self.assertLess(rms, 1e-10)
                m = assess(xy, h, math.copysign(1, degrees))
                self.assertEqual(m["flags"], "ok")
                self.assertAlmostEqual(m["body_deg"], degrees, places=7)

    def test_angle_limit(self):
        for degrees in (49.99, 50.01):
            xy, h = self.arc(degrees=degrees)
            flags = assess(xy, h, 1)["flags"]
            self.assertEqual(flags, "ok" if degrees > 50 else "angle")

    def test_reversed_direction(self):
        xy, h = self.arc()
        self.assertIn("angle", assess(xy, h, 1)["flags"])

    def test_line(self):
        a = np.arange(100)
        with self.assertRaises(ValueError):
            circle(np.c_[a, 2 * a])

    def test_short(self):
        xy, h = self.arc()
        self.assertIn("short", assess(xy[:100], h[:100], -1)["flags"])
        self.assertNotIn("short", assess(xy[:101], h[:101], -1)["flags"])


if __name__ == "__main__":
    unittest.main()
