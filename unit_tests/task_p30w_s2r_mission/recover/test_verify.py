import unittest
from s2r_mission import recover_verify as v
from s2r_mission import recover as r


class Crediting(unittest.TestCase):
    def test_no_reset(self):
        self.assertTrue(v.credit(200,400,260,260,None,False,False,False))
    def test_after(self):
        self.assertFalse(v.credit(200,400,420,420,None,False,False,False))
    def test_precondition(self):
        self.assertFalse(v.credit(200,400,180,180,None,False,False,False))
    def test_preempt(self):
        self.assertFalse(v.credit(200,400,260,240,None,False,False,False))
    def test_drive(self):
        for flags in [(True,False,False),(False,True,False),(False,False,True)]:
            self.assertFalse(v.credit(200,400,260,260,None,*flags))
    def test_restarted(self):
        self.assertFalse(v.credit(200,400,260,260,400,False,False,False))
    def test_modified(self):
        log=[dict(t=i*20,local=[4.,6.],payload=None if i<2 else
                  r.measure((4,6,.3),(4,6),i-2,(i-2)*20),issue=None,margin=None,blocked=False,
                  since=None,window=None) for i in range(3)]
        log[-1]['payload']['seq']=1
        with self.assertRaises((RuntimeError,ValueError,AssertionError)):
            v.replay((4,6),log)
    def test_half_step(self):
        import numpy as np
        self.assertEqual(v.stereo_input(np.array([[6.2945,3.]])),[[6.295,3.]])
