from unittest import TestCase
import numpy as np
from s2r_frameguard.audit import recompute

class IndependentObserver(TestCase):
    def test_timer(self):
        images=np.zeros((4,2,2,2))
        positions=np.asarray([[0,0,.1],[0,0,.2],[0,0,.3],[0,0,.3]])
        t=np.arange(4)*100
        with self.assertRaises(ValueError):recompute(images,t,t+100,positions,np.arange(4),t+101)
    def test_no_lookahead(self):
        t=np.arange(4)*100
        pos=np.asarray([[0,0,0],[0,0,0],[.001,0,0],[.01,0,0]])
        images=np.zeros((4,2,2,2))
        e=recompute(images,t,t+120,pos,np.arange(4),t+120)
        self.assertEqual(e.tolist(),[[0,0,0,0],[0,0,0,0],[3,0,0,0],[3,1,3,1]])
    def test_unordered(self):
        t=np.arange(4)*100
        with self.assertRaises(ValueError):
            recompute(np.zeros((4,2,1)),t,t+100,np.zeros((4,3)),np.array([1,2,2,3]),t+80)
