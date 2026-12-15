import unittest
import numpy as np
from s2r_newaisle.distances import points,deviations
class PathComparison(unittest.TestCase):
    def test_dwell(self):
        a=np.array([[0.,0],[0,0],[0,2],[3,2]])
        b=np.array([[0.,0],[0,1],[0,2],[3,2],[3,2]])
        self.assertEqual(deviations(a,b)['peak_ms'],40)
        self.assertEqual(deviations(a,b)['peak_mm'],1000)
        np.testing.assert_allclose(points(a),points(b))
    def test_missing(self):
        with self.assertRaises(ValueError):points(np.zeros((2,2)))
        with self.assertRaises(ValueError):points(np.array([[0.,1.],[0.,np.nan]]))
