import unittest
import numpy as np
from s2r_coasting import change_math as a

class Change(unittest.TestCase):
    def test_exact_threshold(self):
        self.assertFalse(a.large(.199999999))
        self.assertTrue(a.large(-.20))
        self.assertTrue(a.large(.205))
        with self.assertRaises(ValueError):a.large(np.nan)
    def test_first_hold(self):
        t=np.arange(10)*2*a.MS
        x=np.array([-1.,0.,0.,.25,.25,.25,.27,.26,.1,.4])
        r=a.jump(t,x,t[3],t[-1],True)
        self.assertEqual((r['delta'],r['previous_ms'],r['held_ms'],r['over_ms']),(.25,4.,6.,10.))
        self.assertFalse(r['over_censored'])
        r=a.jump(t,-x,t[3],t[7],True)
        self.assertTrue(r['over_censored'])
        self.assertEqual(r['over_ms'],8.)
    def test_permanent_zero(self):
        t=np.arange(10)*2*a.MS
        x=np.array([3.,2.,2.,0.,0.,0.,0.,0.,0.,0.])
        r=a.jump(t,x,t[3],t[-1],False)
        self.assertTrue(r['held_censored'])
        self.assertEqual(r['held_ms'],12.)
        self.assertIsNone(r['over_ms'])
    def test_trigger(self):
        self.assertEqual(a.cross([0,.02,.03,.01,.02,.02,.02],.02),2.)
        self.assertIsNone(a.cross([0,.002,.02,.02],.02))

class Attribution(unittest.TestCase):
    def test_command_field(self):
        u=np.arange(6*16*6).reshape(6,16,6)
        y=a.command(u,1,3,'hips')
        x=u.copy()
        x[1:3,:4,0]=u[0,:4,0]
        np.testing.assert_array_equal(y,x)
        self.assertFalse(np.shares_memory(y,u))
        y=a.command(u,1,3,15)
        np.testing.assert_array_equal(y[2,15],u[0,15])
        np.testing.assert_array_equal(y[1:3,:15],u[1:3,:15])
    def test_block_ambiguity(self):
        from s2r_coasting.change_score import measurement
        t=np.arange(150,dtype='int64')*2*a.MS
        u=np.zeros((len(t),16,6))
        u[:,:,3]=25.
        u[:,:,5]=60.
        u[10:,:,0]=.2
        u[20:,:,0]=.4
        x=np.zeros((len(t),16))
        axis=[f'{i}_hip_joint' for i in range(16)]
        trial=measurement(axis,t,u,t,x,x,t[20])
        self.assertEqual(len(trial),16)
        self.assertTrue(all(r['status']=='ambiguous_command' for r in trial))
    def test_counterfactual_support(self):
        t=np.arange(8,dtype='int64')*a.MS
        x=np.array([0.,.4,.4,0.,-.1,-.1,-.2,-.2])
        z=a.jump(t,x,t[3],t[-1],True)
        self.assertEqual(z['over_ms'],4)
        self.assertTrue(z['over_censored'])
        with self.assertRaises(ValueError):a.jump(t,x,t[3]-1,t[-1],True)
        with self.assertRaises(ValueError):a.jump(t,x,t[3],t[-1]+1,True)
