import unittest
import numpy as np
from drift_axes import memory, segments, content


class Memory(unittest.TestCase):
    def test_contraction(self):
        for method in ("none", "fore", "side", "cycle", "arc"):
            x = memory(method, 0.0, 0.1, 2.0)
            self.assertEqual(tuple(x), (1.0, 1.0))
            y = memory(method, 1.0, 0.1, 2.0)
            self.assertTrue(np.all(y >= 0) and np.all(y <= 1))
        self.assertAlmostEqual(memory("cycle", 1.0, 0.1, 2.0)[0], np.exp(-0.04))
        self.assertAlmostEqual(memory("arc", 1.0, -0.1, 2.0)[0], np.exp(-0.002))

    def test_windows(self):
        a = np.zeros((960, 4))
        a[:40, 1] = 100.0
        a[-1, 1] = 200.0
        r = segments(a)
        self.assertEqual(len(r), 4)
        self.assertAlmostEqual(r[1]["peak_20ms_N"], 100.0)
        self.assertAlmostEqual(r[1]["when_20ms_ms"], 0.0)
        self.assertAlmostEqual(r[1]["peak_ms"], 479.5)
        self.assertAlmostEqual(r[1]["impulse_Ns"], 2.1)
        for bad in (a[:-1], -a, a[:, 2:], np.full_like(a, np.nan)):
            with self.assertRaises(ValueError):
                segments(bad)

    def test_raw_exposures_retained(self):
        self.assertEqual(len(content("exposed")), 40)
        self.assertEqual(len(content("direct")), 135)
