import unittest
import numpy as np
from s2r_sweep.seeded import past,tilt,targets,limits,support

class Test(unittest.TestCase):
    def test_prior(self):
        t=np.array([10,21,29])
        self.assertEqual(past(t,21,4),1)
        self.assertEqual(past(t,24,4),1)
        for n in (5,27,60):
            with self.assertRaises(ValueError):past(t,n,4)

    def test_roll_yaw(self):
        a,b=.23,.67
        c,s=np.cos(a),np.sin(a)
        v,w=np.sin(b),np.cos(b)
        np.testing.assert_allclose(tilt([s,0.,0.,c],2*b),[w*c,w*s,v*s,v*c])
        np.testing.assert_allclose(tilt([w*s,v*s,v*c,w*c],0),[c,s,0,0],atol=1e-12)
        with self.assertRaises(ValueError):tilt([0,0,0,0],0)

    def test_strict_thresholds(self):
        self.assertEqual(limits([0.,5.,5.1,45.,48.]),(.001,.002))
        self.assertEqual(limits([3.,2.]),(None,None))

    def test_support(self):
        self.assertAlmostEqual(support(6,np.array([2.,3.,5.]),np.array([0.,-.6,.8])),5.8)
        self.assertAlmostEqual(support(5,np.array([2.,3.,0.]),np.array([0.,-.6,.8])),3.6)
        with self.assertRaises(ValueError):support(0,np.ones(3),np.ones(3))

    def test_drive(self):
        t=np.arange(4,8)*500000
        mt=np.array([0,2000000,4000000])
        u=np.zeros((3,2,6));u[1,:,0]=1.;u[2,:,0]=2.
        v=targets(t,mt,u,[0,2])
        np.testing.assert_array_equal(v[:,:,0],[[1.,0.],[1.,0.],[1.,1.],[1.,1.]])
        with self.assertRaises(ValueError):targets(t,mt,u,[0,-1])
        with self.assertRaises(ValueError):targets(t,mt,u,[0,8])

    def test_gravity_invariance(self):
        from s2r_sweep.seeded import inclination
        q=np.array([[.12,0.,0.,np.sqrt(1-.12**2)]])
        np.testing.assert_allclose(inclination(q,q*.999),0.,atol=1e-5)
