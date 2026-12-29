import unittest
import numpy as np


class History(unittest.TestCase):
    def test_boundaries(self):
        from history_check import segments
        import four

        data = four.data()
        v = four.load_log("v037")
        rows = segments(data, v, "v037")
        self.assertEqual(len(rows), 4)
        self.assertAlmostEqual(rows[-1]["end_bias"], 8.5165, places=4)
        for i, r in enumerate(rows):
            self.assertAlmostEqual(
                r["end_bias"] - r["begin_bias"], r["turn_drift"] + r["stop_drift"]
            )
            if i:
                self.assertEqual(r["begin_bias"], rows[i - 1]["end_bias"])

    def test_window(self):
        from history_check import profiles
        import four

        d, v = four.data(), four.load_log("v037")
        scores, axes = profiles(d, v, "v037")
        self.assertEqual(len(scores), 4)
        self.assertEqual(len(axes), 64)
        self.assertEqual(len({k["axis"] for k in axes}), 16)
        z = next(r for r in scores if r["window"] == "D06")
        self.assertAlmostEqual(z["wheel"], 2.2521, places=4)
        self.assertTrue(np.isfinite([r["feedback_rmse"] for r in axes]).all())
