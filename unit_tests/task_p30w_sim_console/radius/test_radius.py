import numpy as np
import unittest
import math
from p30w_console import radius as control


class Arcs(unittest.TestCase):
    def setUp(self):
        self.assertTrue(hasattr(control, "Turns"))
        self.t = control.Turns()
        self.n = 0

    def feed(self, n, r=0.74, w=0.5, v=0.25, bad=False):
        for j in range(n):
            a = 3.1 + j * 0.02 * w
            pos = [
                5 + r * math.sin(a),
                2 - r * math.cos(a),
                math.remainder(a, math.tau),
            ]
            if bad:
                pos = [5 + 0.005 * j, 2, math.remainder(a, math.tau)]
            self.t.observe([self.n * 20, -1, v, 0, w, v, 0, w], pos)
            self.n += 1

    def test_circle(self):
        self.feed(200)
        m = self.t.current
        self.assertAlmostEqual(m["nominal"], 0.5)
        self.assertAlmostEqual(m["radius"], 0.74, places=6)
        self.assertTrue(40 <= m["samples"] <= 170)

    def test_right(self):
        self.feed(220, w=-0.30)
        self.assertAlmostEqual(self.t.current["radius"], 0.74)
        self.assertAlmostEqual(self.t.current["nominal"], 0.25 / 0.30)

    def test_short(self):
        self.feed(65)
        self.assertIsNone(self.t.current["radius"])

    def test_not_curve(self):
        self.feed(160, bad=True)
        self.assertIsNone(self.t.current["radius"])

    def test_reset_when_tuned(self):
        self.feed(240)
        self.feed(10, v=0.15)
        self.assertIsNone(self.t.current["radius"])
        self.assertAlmostEqual(self.t.history[-1]["radius"], 0.74)
        self.feed(5, w=0)
        self.assertIsNone(self.t.current)

    def test_pure(self):
        self.feed(150, v=0)
        self.feed(100, w=0)
        self.assertIsNone(self.t.current)
        self.assertFalse(self.t.history)

    def test_window(self):
        self.feed(540)
        self.assertLessEqual(self.t.current["samples"], 400)

    def test_gap(self):
        self.feed(150)
        self.n += 10
        self.feed(12)
        self.assertIsNone(self.t.current["radius"])


class Overlay(unittest.TestCase):
    def test_center(self):
        t = control.Turns()
        for j in range(181):
            a = 0.013 * j
            t.observe(
                [20 * j, -1, 0.21, 0, 0.65, 0.21, 0, 0.65],
                [1.2 + 0.35 * math.sin(a), 3.6 - 0.35 * math.cos(a), a],
            )
        self.assertIn("center", t.current)
        np.testing.assert_allclose(t.current["center"], [1.2, 3.6])
        self.assertGreater(len(t.trail()), 20)
        t.finish()
        self.assertGreater(len(t.trail()), 20)
        t.observe([3620, -1, 0.2, 0, 0.45, 0.2, 0, 0.45], [2, 3, 0])
        self.assertFalse(t.trail())
