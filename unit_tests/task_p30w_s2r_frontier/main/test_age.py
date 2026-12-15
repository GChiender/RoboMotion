import unittest
import numpy as np
from s2r_frontier.age import delayed
from s2r_margin.common import Straight

def step(c,x,drive=False,wheel=12.5,v=.2):
    c.observe(x,0.,0.,(0.,0.),0.)
    u=np.zeros((16,6));u[-4:,4:]=[5.,60.]
    return c.apply(np.array([float(drive),0.,0.]),np.full(4,wheel),np.full(4,v),u)

class Age(unittest.TestCase):
    def test_pre_stop_lag(self):
        for sync in [False,True]:
            c=delayed(100,sync)('ramp')
            for i in range(5):step(c,-.01*(5-i),True)
            effort=[step(c,0.)[-1,2] for _ in range(10)]
            self.assertEqual([i for i,e in enumerate(effort) if e],[] if sync else list(range(4,10)))
    def test_exact_threshold_and_release(self):
        for ms in (0,40,100,200):
            c=delayed(ms,True)('ramp')
            for i in range(11):step(c,0.,True)
            for i in range(2):step(c,0.)
            vals=[step(c,x)[-1,2] for x in [.035,.035001]+[0.]*10]
            self.assertEqual(next(i for i,y in enumerate(vals) if y),1+ms//20)
            self.assertFalse(step(c,.5,True)[-4:,2].any())
            self.assertFalse(c.drift)
            for _ in range(15):self.assertEqual(step(c,.5)[-1,2],0.)

    def test_aged_anchor_at_clipping(self):
        c=delayed(40,True)('ramp')
        step(c,-.2,True)
        step(c,-.12,wheel=11.)
        for _ in range(5):self.assertEqual(step(c,0.)[-1,2],0.)
        self.assertEqual(c.stop[0],0.)
        self.assertFalse(c.spin)

    def test_same_with_no_lag(self):
        ref=Straight('ramp');c=delayed(0,True)('ramp')
        for k in range(100):
            args=(.002*k,k%30==2,12.5,(k%3)*.14)
            self.assertTrue(np.array_equal(step(ref,*args),step(c,*args)))

    def test_bad_clocks(self):
        for v,flag in [(True,True),(-100,True),(1,True),(100,1),(100.,False),(201,True)]:
            with self.assertRaises(ValueError):delayed(v,flag)
    def test_reject_missing_pose(self):
        c=delayed(100,True)('ramp')
        step(c,.1)
        with self.assertRaises(ValueError):c.apply(None,None,None,None)
