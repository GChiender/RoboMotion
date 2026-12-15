import unittest
import numpy as np
from s2r_contact import spin as s


class Spin(unittest.TestCase):
    def test_separate(self):
        self.assertEqual(s.runs(np.array([0,1,1,1,1,1,0,1,1,1,1,1,1,0],bool),3,1),[(2,5),(8,12)])
        self.assertEqual(s.runs(np.ones(14,bool)),[])
    def test_at_split(self):
        ts=np.array([10,14,18,22])
        t=np.array([0,2,9,13,16,17,20])
        u=np.array([2.,2.,4.,4.,5.,5.,8.])
        a,b,x=s.changes(ts,t,u,2)
        np.testing.assert_array_equal(a,[2.,4.,5.])
        np.testing.assert_array_equal(b,[4.,4.,5.])
        np.testing.assert_array_equal(x,[1,4,4])
    def test_no_past(self):
        with self.assertRaises(ValueError):s.changes(np.array([1,3]),np.array([1]),np.array([3.]),1)
    def test_many(self):
        with self.assertRaises(ValueError):s.changes(np.array([1,8]),np.array([0,2,3]),np.array([3.,2.,4.]),0)
    def test_step(self):
        y=s.step(1.,5.,.008,0.,.012,0.,1.,0.,0.)
        self.assertAlmostEqual(y,5.-4.*np.exp(-2.))
        self.assertAlmostEqual(s.step(.01,0.,.02,0.,.01,.02,.5,.2,1.),0.)
        self.assertAlmostEqual(s.step(0.,.1,.02,0.,.01,.02,.5,.2,1.),0.)
    def test_leg(self):
        y=s.step(0.,0.,.008,100.,.012,.012,1.,0.,0.)
        self.assertAlmostEqual(y,-.4*(1.-np.exp(-1.)))
