import unittest
import numpy as np
from s2r_horizon import optic_leg as leg


class Geometry(unittest.TestCase):
    def setUp(self):
        self.p=np.array([[[.2,.3],[-.2,.3],[.2,-.3],[-.2,-.3]]])
    def test_rotating_contact(self):
        m=np.stack((self.p[:,:,1],-self.p[:,:,0]),axis=-1)
        self.assertAlmostEqual(leg.invert(self.p,m*.1+[.12,.29])[0],.1)
    def test_singular(self):
        with self.assertRaises(ValueError):leg.invert(self.p*0,self.p)
    def test_zero(self):
        q=np.zeros((3,16))
        p=leg.geometry()
        r=leg.solve(np.array([1,2,3]),q,p,1,3)
        self.assertEqual(r['yaw'],0.)
    def test_roll(self):
        q=np.zeros((3,16))
        q[:,3::4]=[-2.,-2.,2.,2.]
        p=leg.geometry()
        r=leg.solve(np.array([0,10000000,20000000]),q,p,0,20000000)
        self.assertGreater(r['spin'],0)
        self.assertAlmostEqual(r['leg'],0.)
    def test_split(self):
        from s2r_horizon.optic_axis import split
        q=np.random.default_rng(2).normal(0,.05,(5,16))
        geom=leg.geometry()
        pts,legs,wheel=leg.patch(q,geom)
        parts=split(q,geom,np.ones(4)*.2)
        np.testing.assert_allclose(parts[:3].sum(0),legs,atol=1.e-13)
        np.testing.assert_allclose(parts[3],wheel*.2,atol=1.e-13)
