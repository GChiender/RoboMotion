import unittest
import numpy as np
from s2r_rgb import catalog as c
class Geometry(unittest.TestCase):
    def test_segment(self):
        self.assertTrue(callable(c.distance))
        xy=np.array([[.2,1.1],[-.12,-.05],[1.08,-.06]])
        a=np.zeros_like(xy)
        b=np.array([[1.,0]]*3)
        np.testing.assert_allclose(c.distance(xy,a,b),[1.1,.13,.1])
        np.testing.assert_allclose(c.distance(xy,a,a),np.linalg.norm(xy,axis=1))
