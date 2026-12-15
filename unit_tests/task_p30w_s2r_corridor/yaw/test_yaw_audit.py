import unittest
import numpy as np
from s2r_corridor.yaw_audit import lock_series

class TestTiming(unittest.TestCase):
    def test_saturated(self):
        c=np.zeros((15,12));c[:,0]=np.arange(15)*20;c[6,2]=12.49
        off=np.ones(15,bool);off[8]=False
        self.assertEqual(lock_series(c,off).tolist(),[0,0,0,0,1,2,0,0,0,0,0,0,0,1,2])
    def test_slow(self):
        c=np.zeros((17,12));c[:,0]=np.arange(17)*20;c[2,6]=.15001;c[3,6]=.15
        self.assertEqual(lock_series(c,np.ones(17,bool)).tolist(),[0]*7+list(range(1,11)))
