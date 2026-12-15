import numpy as np
import unittest
from s2r_corridor import contact_angles as a
class TestDecompose(unittest.TestCase):
    def test_halves(self):
        x=np.array([[1,0,0],[0,0,-1],[0,1,0]])
        y=np.array([[0,0,1],[0,1,0],[-1,0,0]])
        R=y@x
        np.testing.assert_allclose(a.rotate(R,0,0),np.eye(3))
        np.testing.assert_allclose(a.rotate(R,1,1),R,atol=1e-10)
        hx=a.rotate(R,.5,0)
        hy=a.rotate(R,0,.5)
        np.testing.assert_allclose(hy@hy@hx@hx,R,atol=1e-10)
