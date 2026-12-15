import unittest
import numpy as np
from s2r_margin.control import Guard

class Cases(unittest.TestCase):
    def setUp(self):
        self.g=Guard('ramp')
        self.mit=np.zeros((16,6));self.mit[-4:,4:]=[12,60]
        self.zero=np.zeros(3);self.q=np.full(4,13.);self.v=np.full(4,.09)
    def tick(self,v):
        return self.g.apply(self.zero,self.q,v,self.mit)
    def test_roll(self):
        for _ in range(28):np.testing.assert_array_equal(self.tick(self.v),self.mit)
        for _ in range(30):y=self.tick(self.v)
        self.assertTrue((y[-4:,2]<0).all())
        np.testing.assert_array_equal(y[:12],self.mit[:12])
        np.testing.assert_array_equal(y[-4:,[0,1,3,4,5]],self.mit[-4:,[0,1,3,4,5]])
        self.assertTrue((self.mit[:,2]==0).all())
    def test_turn(self):
        sign=np.array([-1,1,-1,1])
        for _ in range(60):y=self.tick(sign*self.v)
        self.assertTrue((y[-4:,2]*sign<0).all())
        self.assertAlmostEqual(y[-4:,2].sum(),0.)
        u=np.array([0.,0.,.01])
        self.assertTrue(np.array_equal(self.g.apply(u,self.q,self.v,self.mit),self.mit))
        for _ in range(8):np.testing.assert_array_equal(self.tick(sign*self.v),self.mit)
    def test_jitter(self):
        for i in range(100):
            np.testing.assert_array_equal(self.tick(self.v*(-1)**i),self.mit)
    def test_bounds(self):
        peak=0
        for _ in range(200):
            x=self.tick(self.v*2);peak=max(peak,np.max(abs(x[-4:,2])))
        self.assertTrue(.01<peak<=1.2)
    def test_no_data(self):
        with self.assertRaises(ValueError):self.tick(np.full(4,np.nan))
        self.mit[-1,1]=1
        with self.assertRaises(ValueError):self.tick(self.v)
    def test_nonclipped(self):
        from s2r_drift.watch import Bounded
        old=Bounded('ramp')
        for _ in range(100):
            np.testing.assert_array_equal(old.apply(self.zero,self.v,self.v,self.mit),self.g.apply(self.zero,self.v,self.v,self.mit))
