import unittest
import cv2
import numpy as np
from s2r_initial import optic

class TestOptic(unittest.TestCase):
    def test_shift(self):
        x=np.random.default_rng(1).integers(0,255,(180,320),dtype=np.uint8)
        for d in (0,16,-15):
            flow,n=optic.shift(x,np.roll(x,d,axis=1))
            self.assertAlmostEqual(flow,d,delta=.2)
            self.assertGreaterEqual(n,4)
    def test_gap(self):
        self.assertEqual(optic.intervals(np.r_[np.zeros(5),np.ones(20)*7,np.zeros(4),np.ones(20)*-7]),[(5,24,1),(29,48,-1)])
    def test_loop(self):
        self.assertAlmostEqual(optic.cross(-3,1,1),.75)
        self.assertAlmostEqual(optic.cross(3,-1,-1),.75)
        self.assertIsNone(optic.cross(-3,1,-1))
        self.assertIsNone(optic.cross(2,3,1))
    def test_flat(self):
        x=np.ones((180,320),np.uint8)
        self.assertEqual(optic.shift(x,x),(0,0))

class TestClosure(unittest.TestCase):
    def test_shortcut(self):
        from s2r_initial.optic_loop import spans
        self.assertEqual(spans([-21.,10.,-6.,5.],[9,10,4,10],1),[0])
        self.assertEqual(spans([-21.,10.,-6.,5.],[9,10,8,10],-1),[1])
    def test_geometry(self):
        from s2r_initial.optic_loop import key,align
        a=np.random.default_rng(11).integers(0,255,(360,640),dtype=np.uint8)
        b=np.roll(a,12,axis=1)
        dx,n,ok=align(key(a),key(b))
        self.assertTrue(ok)
        self.assertGreaterEqual(n,12)
        self.assertAlmostEqual(dx,6.,delta=.2)
        self.assertFalse(align(key(a),key(np.zeros_like(a)))[-1])
    def test_time(self):
        from s2r_initial.optic_loop import when
        t=1_700_000_000_000_000_000
        self.assertEqual(when([t,t+100_000_000],0,.25),t+25_000_000)

class TestFreeze(unittest.TestCase):
    def test_stop(self):
        from s2r_initial.optic_lock import settled
        self.assertEqual(settled([0,5,3,2,.6,.3,.5,.4,.1],2,9),4)
        self.assertIsNone(settled([5,2,0,0,0,0,-5],1,6))
    def test_ambiguous(self):
        from s2r_initial.optic_lock import laps
        self.assertEqual(laps(2600,1300),2)
        with self.assertRaises(ValueError):laps(1920,1300)
    def test_scale(self):
        from s2r_initial.optic_lock import scale
        self.assertAlmostEqual(scale([500]*10+[1000]*3),500)

class TestScore(unittest.TestCase):
    def test_unwrap_signed(self):
        from s2r_initial.optic_score import heading
        for sign in (1,-1):
            t=np.radians(np.linspace(10,730,101)*sign)
            q=np.column_stack([0*t,0*t,np.sin(.5*t),np.cos(.5*t)])
            np.testing.assert_allclose(heading(q),np.degrees(t),atol=1e-8)
    def test_no_future_or_padding(self):
        from s2r_initial.optic_score import trace
        origin=1797070548480009599
        T=origin+np.arange(3,dtype=np.int64)*5_000_000
        y=trace(T,[0.,5.,10.],6_000_000)
        self.assertAlmostEqual(y(origin+2_500_000),2.5)
        with self.assertRaises(ValueError):y(origin-1)
        with self.assertRaises(ValueError):y(origin+10_000_001)
        with self.assertRaises(ValueError):trace(T,[0.,5.,10.],4_000_000)
    def test_integral(self):
        from s2r_initial.optic_score import wz
        w=wz(np.array([0,500_000_000,1_000_000_000]),np.full(3,np.pi))
        np.testing.assert_allclose(w,[0.,90.,180.])
