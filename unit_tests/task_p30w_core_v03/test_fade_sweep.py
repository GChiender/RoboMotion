import unittest
import numpy as np


class Sweep(unittest.TestCase):
    def test_matrix(self):
        import fade_sweep as f

        a = f.plan("original")
        b = f.plan("phase")
        self.assertEqual((len(set(a)), len(set(b))), (1128, 2484))
        self.assertFalse(set(a).intersection(b))
        with self.assertRaises(ValueError):
            f.results("phase", [])

    def test_signed_metrics(self):
        import fade_sweep as f

        a = f.run_job(("step", 1.3, 1, 150, 74))
        b = f.run_job(("step", 1.3, 1, 150, 75))
        self.assertEqual(a[0]["second_deg"], a[2]["second_deg"])
        self.assertEqual(b[0]["second_deg"], b[2]["second_deg"])
        self.assertNotEqual(b[1]["second_deg"], b[2]["second_deg"])
        self.assertAlmostEqual(
            abs(b[1]["second_deg"] - a[1]["second_deg"]), 6.621139443953609, places=7
        )
        self.assertTrue(np.all([r["ok"] for r in a + b]))
