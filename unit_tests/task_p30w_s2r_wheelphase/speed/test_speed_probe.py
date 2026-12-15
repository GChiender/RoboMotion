import unittest,numpy as np
from s2r_wheelphase.speed_math import flow,trail
class Probe(unittest.TestCase):
    def test_origin(self):
        r=np.eye(3)[None]
        np.testing.assert_allclose(flow(r,np.array([[0.,0.,2]]))[0],[[0,-2,0],[2,0,0]])
    def test_rot(self):
        r=np.array([[[0,-1.,0],[1,0,0],[0,0,1]]])
        np.testing.assert_allclose(flow(r,np.array([[1.,0.,0]]))[0],[[0,0,1],[0,0,0]])
    def test_bad_rotation(self):
        with self.assertRaises(ValueError):flow(np.ones((1,3,3)),np.ones((1,3)))
    def test_bad_rate(self):
        with self.assertRaises(ValueError):flow(np.eye(3)[None],np.array([[0.,0.,np.nan]]))
    def test_average(self):
        z=np.arange(18.)[:,None]
        np.testing.assert_allclose(trail(z,np.array([12,13])),[[7.5],[8.5]])
    def test_invalid(self):
        z=np.arange(18.)[:,None];z[3]=np.nan
        self.assertTrue(np.isnan(trail(z,np.array([12]))).all())
    def test_short(self):
        with self.assertRaises(ValueError):trail(np.ones((10,2)),np.array([8]))
