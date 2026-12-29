from sample_clocks import match, check_archive, scale_parts
import unittest
import numpy as np


class CausalTime(unittest.TestCase):
    def test_no_future(self):
        t = np.array([1, 6, 11, 16], dtype=np.int64)
        h = t + 11111111 + np.array([0, 0, 6, 4])
        b = np.array([1, 6, 12], dtype=np.int64)
        bh = b + 11111111
        i, j = match(t, h, b, bh)
        np.testing.assert_array_equal(i, [0, 1, 2])
        np.testing.assert_array_equal(j, [0, 1, 1])
        with self.assertRaises(ValueError):
            match(t, h, b - 2, bh)
        with self.assertRaises(ValueError):
            match(t, h[::-1], b, bh)

    def test_scale(self):
        r = scale_parts(2.0, 2.05, -90.0, -2.0)
        self.assertAlmostEqual(r["scale_deg"], -2.25)
        self.assertAlmostEqual(r["variation_deg"], 0.25)
        with self.assertRaises(ValueError):
            scale_parts(0, 1, 1, 1)

    def test_archived(self):
        spans, join, warp = check_archive()
        self.assertEqual((len(spans), len(join), len(warp)), (10, 10, 25))
        self.assertEqual(sum(r["future"] for r in join), 0)
        self.assertTrue(all(r["changed"] == 0 for r in join if r["stream"] == "state"))
        self.assertEqual(
            sum(
                r["changed"]
                for r in join
                if r["stream"] == "imu" and r["name"] in ("D04", "D05")
            ),
            217,
        )
