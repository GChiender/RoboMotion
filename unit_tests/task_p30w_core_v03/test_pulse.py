import unittest
import numpy as np


class Pulse(unittest.TestCase):
    def test_causal_filter(self):
        from pulse import signal

        for w in (-1.3, 0.72):
            for n in (1, 10, 15, 50):
                x = signal("direct", w, n)
                y = signal("filtered", w, n)
                self.assertEqual(len(y), n + 18)
                self.assertEqual(x[:n].tolist(), [w] * n)
                self.assertAlmostEqual(y[0], 0.01 * w)
                self.assertAlmostEqual(y[-1], 0.01 * w)
                self.assertAlmostEqual(sum(y), sum(x))

    def test_opposite_and_stop(self):
        from pulse import trial

        a, b = [trial(("filtered", w, 50, "v036")) for w in (-1.3, 1.3)]
        self.assertAlmostEqual(a["target_deg"], -b["target_deg"])
        for r in (a, b):
            self.assertTrue(r["stop"])
            self.assertFalse(r["opposite"])
            self.assertEqual(r["triggers"], 0)
            self.assertAlmostEqual(r["error_deg"], r["settled_deg"] - r["target_deg"])

    def test_no_mixed_or_missing(self):
        from pulse import summarize

        with self.assertRaises(ValueError):
            summarize([])
        with self.assertRaises(ValueError):
            summarize([dict(shape="filtered", w=1.3, ticks=15, version="v036")] * 2400)
