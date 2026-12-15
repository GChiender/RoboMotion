import numpy as np
import unittest
from s2r_rgb import contact as c


class Primitives(unittest.TestCase):
    def test_prior(self):
        self.assertTrue(callable(getattr(c,'prior',None)))
        t=np.array([10,11,13],dtype='int64')
        np.testing.assert_array_equal(c.prior(t,[10,12,13],2),[0,1,2])
        for v in [t[::-1],np.array([10,10,11]),np.array([10,11,14])]:
            with self.assertRaises(ValueError): c.prior(v,[10,11,13],2)
        with self.assertRaises(ValueError): c.prior(t,[5],2)
        with self.assertRaises(ValueError): c.prior(t,[16],2)
    def test_relative(self):
        self.assertTrue(callable(getattr(c,'relative',None)))
        a=np.array([0.,0.,1.,-.6])
        bottom=np.array([.5,.6,.7,.8])
        z=bottom+.108*np.sqrt(1-a*a)+.0225*abs(a)
        for offset in [0.,45.]:
            np.testing.assert_allclose(c.relative(z+offset,a),[0.,.1,.2,.3],atol=1e-12)
    def test_torque(self):
        self.assertTrue(callable(getattr(c,'torque',None)))
        q=np.array([0.,.1]); v=np.array([1.,-3.]); a=np.array([[1,2,0,80,9,60],[.1,0,1,80,9,100]])
        np.testing.assert_array_equal(c.torque(q,v,a),[60.,28.])
    def test_force(self):
        self.assertTrue(callable(getattr(c,'balance',None)))
        j=np.array([[1,2,0],[2,0,0],[2,3,4.]])
        f=np.array([2,3,70.])
        np.testing.assert_allclose(c.balance(j,-j.T@f,0.),70.)
        with self.assertRaises(ValueError): c.balance(j*0,-j.T@f,0.)
    def test_scores(self):
        self.assertTrue(callable(getattr(c,'metrics',None)))
        m=c.metrics([0,1,1,1],[1,0,1,1])
        self.assertEqual([m[k] for k in ('tp','tn','fp','fn')],[2,0,1,1])
        self.assertAlmostEqual(m['ba'],1./3)
        self.assertIsNone(c.metrics([1,1],[1,1])['ba'])
    def test_phase(self):
        self.assertTrue(callable(getattr(c,'phase',None)))
        t=np.arange(4000)*.002
        a,b=np.cos(2*np.pi*2*t),np.cos(2*np.pi*2.1*t)
        s=c.phase(t,a,b)
        self.assertAlmostEqual(s['advance_deg'],s['span_s']*36,delta=3)
        self.assertAlmostEqual(s['hz_a'],2.,delta=.01)
        self.assertAlmostEqual(s['hz_b'],2.1,delta=.01)
        self.assertIsNone(c.phase(t,a,a*0.))
