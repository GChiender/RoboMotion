import unittest
import numpy as np
import edge_model as em
from edge_initial import scheme, simulate, readback, stats, diagnosis


class Initial(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.src = em.source()

    def test_change_only_prior_legs(self):
        for k in (("D02", 0.7, "nominal", 0), ("D05", 0.9, "all_4ms", 200)):
            before = em.load_trace(em.filename(k))
            original, indices, n, event, meta = scheme(self.src, k, "zero")
            hold, _, _, _, _ = scheme(self.src, k, "hold")
            np.testing.assert_array_equal(original[n:], before["applied"])
            changed = (hold != original).any(axis=2)
            self.assertTrue(changed[:, :12].any(axis=0).all())
            self.assertFalse(changed[:, 12:].any())
            stamps = self.src[0]["target_board_ns"][indices]
            self.assertTrue((stamps[changed] >= event - 30 * em.MS).all())
            self.assertTrue((stamps[changed] < event).all())
            self.assertEqual(meta["changed_wheels"], 0)
            self.assertEqual(meta["same_tick"], 16)
        with self.assertRaises(ValueError):
            scheme(self.src, k, "random")

    def test_trace_alignment(self):
        k = ("D02", 0.7, "nominal", 0)
        traces = {
            mode: simulate(self.src, k, mode) for mode in ("zero", "rolling", "hold")
        }
        measurements = readback(self.src, k, traces)
        self.assertEqual(len(measurements[0]), 4)
        self.assertEqual(
            [r["joint"] for r in measurements[0]],
            [
                r["joint"]
                for r in em.measure(self.src, k, em.load_trace(em.filename(k)))
            ],
        )
        self.assertTrue(all(13 <= r["samples"] <= 16 for r in measurements[0]))
        traces["hold"]["applied"][0, 12, 1] += 0.2
        with self.assertRaises(ValueError):
            readback(self.src, k, traces)

    def test_pre_window(self):
        x = np.zeros((10, 2))
        x[:2, 1] = 0.03
        x[5:, 0] = 0.002
        d = stats(x)
        self.assertTrue(d["moving"])
        self.assertAlmostEqual(d["drift_rad"], 0.002)
        self.assertAlmostEqual(d["peak"], 0.03)
        x[1, 1] = np.nan
        with self.assertRaises(ValueError):
            stats(x)
        self.assertEqual(diagnosis("inside", "unmeasured"), "lost")
        self.assertEqual(diagnosis("different_channel", "overlap"), "gained")
        self.assertEqual(diagnosis("unmeasured", "different_channel"), "neither")
