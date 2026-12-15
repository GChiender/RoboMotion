import unittest
import numpy as np
from s2r_horizon import optic as op

class Center(unittest.TestCase):
    def setUp(self):
        self.xy=np.array([[x,y] for x in np.linspace(-1,1,16) for y in np.linspace(-.7,.7,8)])
        x,y=self.xy.T
        self.dx=16+1.4*x+1.2*y+3*x*x+2*y*y+1*x*y
    def test_center(self):
        self.dx[::9]+=30
        x,n,valid=op.center(self.xy,self.dx)
        self.assertTrue(valid)
        self.assertAlmostEqual(x,16,places=3)
    def test_not_enough(self):
        self.assertFalse(op.center(self.xy[:17],self.dx[:17])[-1])
    def test_narrow(self):
        self.assertFalse(op.center(self.xy/4,self.dx)[-1])
    def test_singular(self):
        self.xy[:,1]=self.xy[:,0]
        self.assertFalse(op.center(self.xy,self.dx)[-1])
    def test_wrong_side(self):
        self.xy[:,1]+=1
        self.assertFalse(op.center(self.xy,self.dx)[-1])
    def test_nonfinite(self):
        self.dx[-1]=np.inf
        with self.assertRaises(ValueError):op.center(self.xy,self.dx)
    def test_middle_symmetry(self):
        v=op.center(self.xy,-self.dx)
        self.assertAlmostEqual(v[0],-16.)
    def test_weak_image(self):
        frame=op.features(np.zeros((360,640),np.uint8))
        self.assertFalse(op.matches(frame,frame)[-1])
    def test_translation(self):
        im=np.random.default_rng(3).integers(0,255,(360,640),np.uint8)
        x,y=op.features(im),op.features(np.roll(im,7,axis=1))
        self.assertAlmostEqual(op.matches(x,y)[0],7.,places=2)
        self.assertAlmostEqual(op.matches(y,x)[0],-7.,places=2)
    def test_wrong_resolution(self):
        with self.assertRaises(ValueError):op.features(np.zeros((720,1280),np.uint8))

class Yaw(unittest.TestCase):
    def test_alias(self):
        self.assertAlmostEqual(op.unwrap(-729.,-8.),-728.)
    def test_ambiguous(self):
        with self.assertRaises(ValueError):op.unwrap(175,0)
    def test_reverse(self):
        self.assertEqual(op.unwrap(715.,-5.),715.)
    def test_none(self):
        self.assertIsNone(op.lap_pixels([0,1,None,1],0,3,.5))
    def test_cross(self):
        self.assertAlmostEqual(op.lap_pixels([0,3,4,9],0,3,.25),9.25)
    def test_bounds(self):
        with self.assertRaises(ValueError):op.lap_pixels([1.,2.],0,1,-.1)
    def test_turnaround(self):
        ends=list(op.phases(4572,4676,1))
        follows=list(op.phases(4679,4784,2))
        self.assertEqual(ends[4][-1],follows[4][1])
        for x,y in zip(ends[:3],ends[1:4]):
            self.assertEqual(x[-1],y[1])

from s2r_horizon import optic_score as sc

class Gain(unittest.TestCase):
    def test_only_development_laps(self):
        rows=[dict(batch=b,turns=n,sr9=value) for b,n,value in [('D1',1,364),('D1',1,-364),('D1',2,750),('D2',1,385),('D2',1,-385)]]
        self.assertAlmostEqual(sc.gain(rows),360/364)
    def test_missing(self):
        with self.assertRaises(ValueError):sc.gain([])
    def test_edge_and_hold(self):
        t=np.array([1,3,7],np.int64)*1000000000
        v=np.array([1.,3.,7.])
        self.assertEqual(sc.integral(t,v,2*10**9,5*10**9,4*10**9),10.5)
        self.assertEqual(sc.integral(t,v,2*10**9,5*10**9,4*10**9,True),7.)
    def test_no_fill(self):
        with self.assertRaises(ValueError):
            sc.integral(np.array([0,1,11]),np.ones(3),1,11,5)
    def test_order(self):
        wheels=sc.WHEELS
        names=wheels[::-1]+list(map(str,range(12)))
        y=np.zeros((1,16))
        y[0,:4]=[3,2,-3,-2]
        self.assertEqual(sc.differential(names,y)[0],5.)
