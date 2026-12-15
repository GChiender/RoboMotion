import unittest
import numpy as np
from s2r_hipphase.gait_math import rises,pairs
class Cycle(unittest.TestCase):
    def setUp(self):
        self.t=np.arange(0,3000,5)
        self.q=-np.cos(2*np.pi*self.t/500.)*.05
    def test_six(self):
        t=rises(self.q,.015)
        self.assertEqual(len(t),6)
        np.testing.assert_allclose(t,np.arange(125,3000,500),atol=5)
    def test_weak(self):self.assertEqual(len(rises(self.q*.1,.015)),0)
    def test_no_fall(self):self.assertEqual(len(rises(self.q+.06,.015)),0)
    def test_flat(self):self.assertEqual(len(rises(self.q*0,.015)),0)
    def test_one_spike(self):
        v=np.full(len(self.q),-.03);v[20]=.04
        self.assertEqual(len(rises(v,.015)),0)
    def test_broken(self):
        self.q[18]=np.nan
        with self.assertRaises(ValueError):rises(self.q,.015)
    def test_window(self):
        with self.assertRaises(ValueError):rises(self.q,.015,30)
    def test_pair(self):
        r,s=rises(self.q,.015),rises(-np.cos(2*np.pi*(self.t-100)/550)*.05,.015)
        state,p=pairs(r,s)
        self.assertEqual(state,'tail')
        self.assertEqual(len(p),5)
        self.assertAlmostEqual((p[-1][1]-p[-1][0])-(p[0][1]-p[0][0]),200,delta=5)
    def test_shift(self):
        t=[100,600,1100,1600]
        self.assertEqual(pairs(t,np.add(t,151))[0],'initial')
    def test_valid(self):
        t=[100,600,1100,1600]
        self.assertEqual(pairs(t,np.add(t,150))[0],'ok')
    def test_short(self):self.assertEqual(pairs([100,600,1100],[100,600,1100])[0],'short')
    def test_missing(self):
        self.assertEqual(pairs([100,600,1100,1600,2100],[100,600,1600,2100])[0],'gap')
    def test_extra(self):
        self.assertEqual(pairs([100,600,1100,1600],[100,600,800,1100,1600])[0],'gap')
