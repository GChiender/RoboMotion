import unittest
import numpy as np
from s2r_frontier.audit import signal
class Replay(unittest.TestCase):
    def test_no_lookahead(self):
        p=np.arange(11)
        self.assertEqual(signal(p,4,6,2,True).tolist(),[4,4,4,5,6,7])
        self.assertEqual(signal(p,4,6,2,False).tolist(),[2,3,4,5,6,7])
    def test_no_wrap(self):
        for align in (True,False):
            self.assertEqual(signal(np.arange(5),0,5,10,align).tolist(),[0]*5)
    def test_invalid_windows(self):
        for args in [(0,8,0),(0,3,-1),(-1,3,0),(0,-1,0)]:
            with self.assertRaises(ValueError):signal(np.arange(5),*args,True)
    def test_short_window(self):
        self.assertEqual(signal(np.arange(9),2,1,4,True).tolist(),[2])
        self.assertEqual(signal(np.arange(9),2,1,4,False).tolist(),[0])
