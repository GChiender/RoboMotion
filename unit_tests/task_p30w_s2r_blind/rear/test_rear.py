import unittest
import numpy as np
from s2r_blind import rear_state as f

class Factorial(unittest.TestCase):
    def test_symmetric_gain(self):
        # Four factors reduce squared errors by 1, 2, 0, -1.
        # The first × second interaction contributes 3 each.
        losses=[20 - (i&1) - (i&2) + (i>>3) - 6*((i&3)==3) for i in range(16)]
        np.testing.assert_allclose(f.gains(losses), [4.,5.,0.,-1.],atol=1e-13)
    def test_inputs(self):
        for loss in [[0.]*15, [1.]*17, [2.]*15+[-1], [3.]*15+[float('nan')]]:
            with self.assertRaises(ValueError):f.gains(loss)
    def test_linearity(self):
        rng=np.random.default_rng(5)
        x=rng.random(16);y=rng.random(16)
        np.testing.assert_allclose(f.gains(x+y),f.gains(x)+f.gains(y))

class State(unittest.TestCase):
    def test_gap(self):
        with self.assertRaises(ValueError):f.sample([1,5,10],[1,2,3],4,4)
    def test_interpolation(self):
        x=np.array([[1.,2.],[5.,8.]])
        np.testing.assert_allclose(f.sample([0,4],x,1,4),[2.,3.5])
        for t in (-1,5):
            with self.assertRaises(ValueError):f.sample([0,4],x,t,4)
    def test_masks(self):
        q=np.arange(23,dtype=float);v=np.arange(22,dtype=float)
        imu=np.arange(7,dtype=float)*-1.
        obs=np.full((16,2),-5.)
        for mask in range(16):
            a,b=f.replace(mask,q,v,imu,obs)
            self.assertEqual(a[6],-3 if mask&4 else 6)
            self.assertEqual(b[5],-6 if mask&4 else 5)
            self.assertEqual(a[18],-5 if mask&1 else 18)
            self.assertEqual(a[-1],22)
            self.assertEqual(b[17],-5 if mask&2 else 17)
            self.assertEqual(b[-1],-5 if mask&8 else 21)
        np.testing.assert_array_equal(q,np.arange(23))
        np.testing.assert_array_equal(v,np.arange(22))
        with self.assertRaises(ValueError):f.replace(16,q,v,imu,obs)
    def test_flip(self):
        np.testing.assert_array_equal(f.orientation(np.array([[1.,0,0,0],[-1.,0,0,0]])),[[1.,0,0,0],[1.,0,0,0]])
    def test_bad_quat(self):
        with self.assertRaises(ValueError):f.orientation(np.zeros((1,4)))

class Blocks(unittest.TestCase):
    def test_boundary(self):
        from s2r_blind.rear_score import align
        x=np.broadcast_to(np.arange(9)[:,None,None]*50+np.arange(41),(9,16,41))
        t=np.array([20250000,40000000,40000001,60000000,200000000])
        y=align(t,x)
        self.assertEqual(y.shape,(16,len(t)))
        np.testing.assert_allclose(y[0],[.5,40,50.000002,90,440])
    def test_no_prior(self):
        from s2r_blind.rear_score import align
        with self.assertRaises(ValueError):align(np.array([20_000_000]),np.zeros((9,16,41)))

class Geometry(unittest.TestCase):
    def test_sign(self):
        from s2r_blind.rear_geo import effective
        np.testing.assert_allclose(effective([3,1,1,3],[0.,.6,0.,0.]),[1,-1.25,-1,1])
        np.testing.assert_allclose(effective([3]*4,[0]*4),np.zeros(4))
    def test_singular(self):
        from s2r_blind.rear_geo import effective
        with self.assertRaises(ValueError):effective([1,0,0,1],[0.,0.,0.,1.])
