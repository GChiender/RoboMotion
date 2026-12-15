import unittest,numpy as np
from s2r_clock import hold_replay as r

class Replay(unittest.TestCase):
    def test_trace(self):
        q=np.zeros((201,13));q[:,3]=1.
        self.assertTrue(r.judge(q,200,[0.,0.,0.])['physical'])
        q[76,7]=.011
        self.assertFalse(r.judge(q,200,[0.,0.,0.])['physical'])
        q[76,7]=0.
        self.assertFalse(r.judge(q,200,[0.,0.,.088])['physical'])
    def test_window(self):
        q=np.zeros((201,13));q[:,3]=1.
        seq=r.motion(q)
        self.assertTrue(seq[-1][1])
        q[199,0]=.01
        self.assertFalse(r.motion(q)[-1][1])
    def test_camera(self):
        q=np.zeros((201,13));q[:,3]=1.
        self.assertTrue(all(x[1] for x in r.vision(q,None)[-101:]))
        self.assertFalse(r.vision(q,2900)[-1][1])
        recent=r.vision(q,1600)
        self.assertTrue(recent[-1][1])
        self.assertFalse(all(x[1] for x in recent[-101:]))
