import unittest
import numpy as np
from drift_parts import split, one
from review import BASE, load_trace


class StageGeometry(unittest.TestCase):
    def test_signed_contributions_not_each_segment_max(self):
        x = np.zeros((55, 3))
        x[26:34, 0] = 3.0
        x[34:, 0] = 2.0
        x[42:, 1] = 4.0
        y = np.full(55, np.pi / 2)
        r = split(x, y, 2, 34)
        self.assertAlmostEqual(r["peak"], np.sqrt(20.0))
        self.assertAlmostEqual(r["peak_x"], 4.0)
        self.assertAlmostEqual(r["peak_y"], -2.0)
        self.assertAlmostEqual(
            sum(r[z + "_share"] for z in ("early", "moving", "release")), np.sqrt(20.0)
        )
        self.assertLess(r["moving_share"], 0.0)
        self.assertEqual(r["peak_phase"], "release")
        self.assertEqual(r["peak_time_s"], 0.8)

    def test_unchanged_when_trajectory_is_static(self):
        x = np.zeros((60, 3))
        y = np.zeros(60)
        self.assertEqual(split(x, y, 0, 40)["peak"], 0.0)
        with self.assertRaises(ValueError):
            split(x, y[:-1], 0, 40)
        with self.assertRaises(ValueError):
            split(x, y, 0, 22)

    def test_peak_is_measured_at_control_rate(self):
        d = load_trace(BASE / "centered/step_0.9_-1.3_150_2.npz")
        r = split(d["pos"], d["yaw"], 152, 302)
        self.assertAlmostEqual(r["peak"], 0.08219104247)
