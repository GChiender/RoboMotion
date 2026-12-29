import numpy as np
import unittest
from reset_contact import contact


class Contact(unittest.TestCase):
    def test_single_pulse(self):
        x = np.zeros((40, 4))
        x[7, 2] = 800
        x[:, 0] = 50
        r = contact(x)
        self.assertEqual(r["peak"], 800.0)
        self.assertEqual(r["wheel"], 2)
        self.assertAlmostEqual(r["ms"], 3.5)
        self.assertAlmostEqual(r["short"], 80.0)
        self.assertAlmostEqual(r["mean20"], 50.0)
        self.assertAlmostEqual(r["same_mean"], 20.0)
        self.assertAlmostEqual(r["impulse"], 0.4)
        self.assertEqual(r["unloaded"], 39)

    def test_invalid(self):
        a = np.zeros((40, 4))
        with self.assertRaises(ValueError):
            contact(a[:39])
        a[2, 1] = -1.0
        with self.assertRaises(ValueError):
            contact(a)
        a[2, 1] = np.nan
        with self.assertRaises(ValueError):
            contact(a)
