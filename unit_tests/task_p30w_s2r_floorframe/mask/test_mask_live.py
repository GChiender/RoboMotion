import unittest
import numpy as np
from s2r_floorframe.mask_live import evaluate,scan

class Vote(unittest.TestCase):
    def setUp(self):
        self.d=np.full(360,2.)
        self.m=self.d.copy()
        self.m[:2]=.25
        self.body=np.full(360,-1.)
    def test_close(self):
        self.assertTrue(evaluate(self.m,self.d,self.body,.4,.05,None).alarm)
    def test_edge_transformed(self):
        self.m[:2]=.42
        self.assertFalse(evaluate(self.m,self.d,self.body,.4,.05,None).alarm)
    def test_nearer_self(self):
        self.body[0]=.1
        r=evaluate(self.m,self.d,self.body,.4,.05,None)
        self.assertFalse(r.alarm)
        self.assertTrue(r.blind and r.strict and r.blocked[0])
    def test_nearer_environment(self):
        self.body[0]=.28
        r=evaluate(self.m,self.d,self.body,.4,.05,None)
        self.assertTrue(r.alarm and not r.blocked[0])
    def test_loss(self):
        r=evaluate(self.m,self.d,self.body,.4,.05,np.arange(360)==0)
        self.assertFalse(r.alarm)
        self.assertTrue(r.lost[0] and r.strict)
    def test_wrap(self):
        self.m[1]=2.
        self.m[-1]=.25
        self.assertTrue(evaluate(self.m,self.d,self.body,.4,.05,None).alarm)
    def test_scan_origin(self):
        room=dict(size=[4.,4.])
        box=[[2.,1.5,2.1,2.5,.2]]
        a=scan((1.,2.,0.),room,box,.12,.4)
        b=scan((1.,2.,0.),room,box,.45,.4)
        self.assertAlmostEqual(a[0],.6)
        self.assertAlmostEqual(b[0],2.6)
    def test_bad(self):
        with self.assertRaises(ValueError):evaluate(self.m,self.d,self.body,.4,.05,np.zeros(360))
