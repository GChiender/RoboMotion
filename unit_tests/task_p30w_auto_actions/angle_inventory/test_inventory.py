import unittest
import numpy as np
from inventory import unwrap, MS

class Tests(unittest.TestCase):
    def test_long_both_signs(self):
        t=np.arange(2001,dtype=np.int64)*5*MS
        for end in (450.,-520.):
            original=np.linspace(130.,130.+end,len(t))
            ang=np.angle(np.exp(1j*np.radians(original)))
            self.assertAlmostEqual(unwrap(t,t,ang)[-1],end,places=6)

    def test_no_link(self):
        t=np.array([0,5,10,15],dtype=np.int64)*MS
        jump=t+[0,0,30*MS,30*MS]
        for board,host in [(jump,t),(t,jump)]:
            with self.assertRaises(ValueError):
                unwrap(board,host,np.zeros(4))

    def test_reset_rejected(self):
        t=np.arange(4,dtype=np.int64)*5*MS
        with self.assertRaises(ValueError):
            unwrap(t,t,np.array([0.,.01,.02,1.]))
