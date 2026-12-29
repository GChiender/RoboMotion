import unittest
import numpy as np


class Summary04(unittest.TestCase):
    def test_every_direction_counts_once(self):
        from g04.report import group
        from g04 import review as r

        d = r.read(r.PREFLIGHT / "eight.pt")
        rows = r.compare.rows(d["data"], d["end_pose"], r.g2.RESERVED)
        m = group(rows, rows, True)
        self.assertEqual(m["n"], 8)
        self.assertEqual(m["improved_wz"], 0)
        self.assertAlmostEqual(
            0.5 * (m["left"] + m["right"]), m["mean"]["wz_rmse_rad_s"]
        )
        self.assertEqual(m["max_added_step"], 0)
        with self.assertRaises(ValueError):
            group(rows[1:], rows, True)
        with self.assertRaises(ValueError):
            group(rows[::-1], rows, True)

    def test_interpolate_raw_matches(self):
        import native

        x = np.arange(18).reshape(9, 2) * 0.1
        p = native.sample(x, np.array([0, 250000, 4000000]))
        np.testing.assert_allclose(p, [x[0], 0.5 * (x[0] + x[1]), x[-1]])
        for t in (-1, 4000001):
            with self.assertRaises(ValueError):
                native.sample(x, np.array([t]))

    def test_circular_bias_and_geometry(self):
        import native

        a = np.array([179.0, -179.0, 180.0])
        c = native.common(a)
        self.assertAlmostEqual(abs(c["offset_deg"]), 180.0)
        self.assertAlmostEqual(c["centered_mae_deg"], 2 / 3)
        c = native.common(np.array([10.0, 15.0, 20.0]))
        self.assertAlmostEqual(c["offset_deg"], 15.0)
