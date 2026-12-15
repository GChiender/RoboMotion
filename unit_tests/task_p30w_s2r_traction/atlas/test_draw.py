import unittest
from s2r_traction.atlas import poly
import numpy as np


class Map(unittest.TestCase):
    def test_map(self):
        self.assertEqual(poly(np.array([[1.,1.],[2.,4.]]),8),'1.000,7.000 2.000,4.000')
    def test_finite(self):
        with self.assertRaises(ValueError):poly(np.array([[1.,np.nan]]),5)
