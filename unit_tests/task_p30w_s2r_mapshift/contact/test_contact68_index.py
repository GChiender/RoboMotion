import numpy as np
from unittest import TestCase
from s2r_mapshift.contact import clipping,episode

class History(TestCase):
    def setUp(self):
        self.t=100000000+np.arange(15,dtype=np.int64)*5000000
        self.f=np.arange(93000000,180000000,2000000,dtype=np.int64)
        self.u=self.f-10000
        self.seed=self.t[9]
    def test_latest(self):
        i,j,k=clipping(self.t,self.f,self.u,self.seed)
        np.testing.assert_array_equal(i,np.arange(1,10))
        self.assertEqual(self.f[j[-1]],self.seed)
        self.assertLess(self.u[k[-1,0]],self.seed-4000000)
        self.assertGreater(self.u[k[-1,4]],self.seed-4000000)
    def test_opaque_suffix(self):
        idx=clipping(self.t,self.f,self.u,self.seed)
        idx2=clipping(*(x[x<=self.seed] for x in (self.t,self.f,self.u)),self.seed)
        for a,b in zip(idx,idx2):np.testing.assert_array_equal(a,b)
    def test_begin(self):
        with self.assertRaises(ValueError):clipping(self.t,self.f,self.u,self.t[7])
    def test_gap(self):
        with self.assertRaises(ValueError):clipping(self.t,np.delete(self.f,[15,16]),self.u,self.seed)
    def test_no_seed(self):
        with self.assertRaises(ValueError):clipping(self.t,self.f,self.u,self.seed+1)
    def test_joint_layout(self):
        q=np.ones((9,16,7))
        v=episode(q,np.arange(9)*400000,True)
        self.assertEqual(v[8,11,0],1.0032)
        np.testing.assert_equal(v[:,12:,0],1.)
        np.testing.assert_equal(q,1.)
    def test_unmoved(self):
        q=np.arange(9*16*7).reshape(9,16,7).astype(float)
        np.testing.assert_equal(episode(q,np.arange(9),False),q[:,:,:2])
    def test_age(self):
        with self.assertRaises(ValueError):episode(np.ones((9,16,7)),np.full(9,-1),False)
