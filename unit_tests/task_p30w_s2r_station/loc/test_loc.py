import unittest
import numpy as np
from s2r_station import loc

class Timings(unittest.TestCase):
    def setUp(self):
        self.p=np.array([[i,c,i*100-4*c,i*100+90,0 if c else 2,1] for i in range(1,8) for c in (0,1)],float)
    def test_latest(self):
        np.testing.assert_array_equal(loc.select(self.p,690)[:,0],[2,3,4,5,6])
        np.testing.assert_array_equal(loc.select(self.p,689)[:,0],[1,2,3,4,5])
    def test_no_fill(self):
        with self.assertRaises(loc.Reject):
            loc.select(np.delete(self.p,(4,5),axis=0),690)
    def test_no_invalid_history(self):
        self.p[5,4]=2
        with self.assertRaises(loc.Reject):loc.select(self.p,690)
    def test_too_old(self):
        with self.assertRaises(loc.Reject):loc.select(self.p,897)
    def test_duplicate(self):
        with self.assertRaises(loc.Reject):loc.select(np.insert(self.p,5,self.p[5],axis=0),690)

class Image(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(64)
        self.images=np.stack([rng.integers(10,245,(54,96,3),dtype=np.uint8)]*5)
        for i,im in enumerate(self.images):im[i,0,1]=0
    def test_still(self):
        self.assertEqual(loc.target(self.images).shape,(5,96*54*3))
    def test_motion(self):
        self.images[0]=self.images[0,::-1]
        with self.assertRaises(loc.Reject):loc.target(self.images)
    def test_duplicate(self):
        self.images[3]=self.images[1]
        with self.assertRaises(loc.Reject):loc.target(self.images)
    def test_texture(self):
        self.images[2]=127
        with self.assertRaisesRegex(ValueError,'texture'):loc.target(self.images)

class Match(unittest.TestCase):
    def test_recover_joint(self):
        scales=np.array([20.,20.,1.,10.,1.,1.])
        x=np.array([3.,-6.,.3,2.,-.25,.1])
        def f(d):
            p=np.r_[1.,d/scales]
            return p/np.linalg.norm(p)
        z=loc.polish(f,f(x),np.zeros(6))
        self.assertLess(np.linalg.norm((x-z)/scales),.01)

    def test_alternate(self):
        a=np.zeros(6);b=a.copy();b[0]=30
        self.assertEqual(loc.verdict(a,b,np.ones(5)*.99,np.full(5,.004)),'ambiguous')
        self.assertEqual(loc.verdict(a,b,np.ones(5)*.99,np.full(5,.005)),'fit')
        self.assertEqual(loc.verdict(a,b,np.ones(5)*.97,np.full(5,.05)),'weak')
        self.assertEqual(loc.verdict(a,b,np.ones(5)*.99,np.array([-.01,.1,.1,.1,.1])),'unstable')
        self.assertNotEqual(loc.verdict(a,a,np.ones(5)*.99,np.ones(5)),'fit')

class Plateaus(unittest.TestCase):
    def test_low_texture(self):
        a=np.full((5,54,96,3),128,dtype=np.uint8)
        a[:,:,::2]=129
        for i in range(5):a[i,i,0,0]=130
        with self.assertRaisesRegex(loc.Reject,'texture'):loc.target(a)
    def test_decision(self):
        self.assertEqual(loc.verdict(np.array([0,0,0,0,2.,0]),np.ones(6),np.ones(5),np.ones(5)),'edge')
    def test_far_challenger(self):
        seed=np.array([21.,0.,0.,0.,0.,0.])
        vec=lambda x:np.r_[x/100.,1.]
        y=loc.polish(vec,vec(np.zeros(6)),seed,exclude=np.zeros(6))
        self.assertTrue(loc.distant(y,np.zeros(6)))
        with self.assertRaises(ValueError):loc.polish(vec,vec(seed),np.zeros(6),exclude=np.ones(6)*.1)
