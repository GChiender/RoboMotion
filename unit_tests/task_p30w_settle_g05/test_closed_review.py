import unittest
import numpy as np
from closed_review import paired, coverage, compare_episode


class FeedbackComparison(unittest.TestCase):
    def test_angle_without_return(self):
        zero = dict(
            final=4,
            goal=3,
            discounted_return=-1,
            peak_error=1,
            peak_xy=0.01,
            tilt=1,
            issue=0,
        )
        a = paired(zero, dict(zero, final=3.9, discounted_return=-2))
        self.assertAlmostEqual(a["angle_gain"], 0.1)
        self.assertTrue(a["angle"])
        self.assertFalse(a["joint"])
        b = paired(zero, dict(zero, final=3.9, discounted_return=-0.9, peak_error=1.02))
        self.assertTrue(b["joint"])
        self.assertFalse(b["strict"])
        with self.assertRaises(ValueError):
            paired(zero, dict(zero, issue=1))
        with self.assertRaises(ValueError):
            paired(zero, dict(zero, goal=2.9))

    def test_voltage_orientation_or_shifted_stream_fails(self):
        x = np.zeros((3, 18, 5, 7), np.float32)
        x[:, :, :, 5] = -1
        x[:, :, :, 6] = 0.30
        x[:, :, :, 2] = 0.075
        zero = np.zeros((3, 18, 16))
        compare_episode(x, zero, zero)
        x[1, 1, 0, 2] = 0.1
        with self.assertRaises(ValueError):
            compare_episode(x, zero, zero)
        x[1, 1, 0, 2] = 0.075
        x[1, -1, -1, 2] = 0.11
        with self.assertRaises(ValueError):
            compare_episode(x, zero, zero)

    def test_all_or_nothing_per_case(self):
        rows = [
            dict(
                label="nominal",
                case=i // 2,
                mu=i % 2,
                angle=1,
                joint=int(i != 0),
                strict=int(i < 2 and i != 0),
                better_return=int(i != 0),
                angle_gain=0.04,
            )
            for i in range(4)
        ]
        a = coverage(rows, 2)
        self.assertEqual((a["angle"], a["joint"], a["strict"]), (2, 1, 0))
        with self.assertRaises(ValueError):
            coverage([*rows, rows[0]], 2)
        with self.assertRaises(ValueError):
            coverage(rows[:-1], 2)
