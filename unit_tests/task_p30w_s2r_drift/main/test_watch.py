import unittest
import numpy as np
from s2r_drift.watch import Watch,Bounded


def sample(t,x=0.,yaw=0.,**kwargs):
    p=dict(xy_m=[x,0.],yaw_rad=yaw,position_pad_m=.005,yaw_pad_deg=.4,conflict=False,age_ms=100)
    p.update(kwargs)
    return t,'sample'+str(t),p


class Drift(unittest.TestCase):
    def setUp(self):
        self.w=Watch()
        for t in range(0,200,20):
            self.assertIsNone(self.w.update(t,True,sample(0) if t==100 else None))

    def test_limit(self):
        self.assertIsNone(self.w.update(200,True,sample(100,.04)))
        for t in range(220,300,20):self.w.update(t,True)
        self.assertEqual(self.w.update(300,True,sample(200,.040001)),'displacement')
        self.assertEqual(self.w.update(320,False),'displacement')

    def test_frozen(self):
        _,_,result=sample(100)
        self.assertEqual(self.w.update(200,True,(100,'sample0',result)),'scan_repeat')

    def test_conflict(self):
        self.assertEqual(self.w.update(200,True,sample(100,.021,conflict=True)),'pose_conflict')

    def test_degenerate(self):
        self.assertEqual(self.w.update(200,True,sample(100,xy_m=None)),'scan_invalid')

    def test_clock(self):
        self.assertEqual(self.w.update(240,True),'tick_gap')

    def test_order(self):
        self.assertEqual(self.w.update(200,True,sample(0)),'scan_clock')

    def test_future(self):
        self.assertEqual(self.w.update(200,True,sample(210)),'scan_clock')

    def test_nan(self):
        self.assertEqual(self.w.update(200,True,sample(100,x=np.nan)),'scan_invalid')

    def test_loss(self):
        self.assertEqual(self.w.update(200,True),'scan_missing')
        self.assertEqual(self.w.update(220,True,sample(100)),'scan_missing')

    def test_turn(self):
        self.assertEqual(self.w.update(200,True,sample(100,yaw=.10)),'rotation')

    def test_new_epoch(self):
        self.assertIsNone(self.w.update(200,False))
        for t in range(220,340,20):
            self.assertIsNone(self.w.update(t,True,sample(220,1.) if t==320 else None))

    def test_wrapped(self):
        w=Watch()
        for t in range(0,220,20):
            frame=sample(t-100,yaw=3.14 if t==100 else -3.14) if t in (100,200) else None
            self.assertIsNone(w.update(t,True,frame))


class Limit(unittest.TestCase):
    def setUp(self):
        self.m=np.zeros((16,6))
        self.m[-4:]=[0,0,0,0,12,60]
        self.b=Bounded('ramp')

    def tick(self,q,c=0):
        return self.b.apply(np.array([0.,0.,c]),np.array([1.,2.,3.,q]),np.zeros(4),self.m)

    def test_exact_and_release(self):
        for _ in range(8):y=self.tick(12.489)
        self.assertGreater(y[-1,3],0)
        np.testing.assert_equal(self.tick(12.49),self.m)
        for _ in range(12):np.testing.assert_equal(self.tick(1),self.m)
        self.tick(1,.02)
        for _ in range(5):y=self.tick(1)
        self.assertGreater(y[-1,3],0)

    def test_negative(self):
        for _ in range(15):np.testing.assert_equal(self.tick(-12.51),self.m)
