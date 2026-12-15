import numpy as np
import unittest
from s2r_prefix.chain import merge
class Sequence(unittest.TestCase):
    def test_shared_ticks(self):
        a=np.arange(10)*20000000
        b=a+160000637
        np.testing.assert_array_equal(merge(a,b),np.arange(18)*20000000)
    def test_no_gap(self):
        a=np.arange(10)*20000000
        for d in (160001001,200000000,0,-120000000):
            with self.assertRaises(ValueError):merge(a,a+d)

class Angles(unittest.TestCase):
    def test_wrap(self):
        from s2r_prefix.turns import angles
        t=np.array([101,111,121],np.int64)
        a=np.deg2rad([179,-179,-177])/2
        q=np.c_[np.zeros((3,2)),np.sin(a),np.cos(a)]
        np.testing.assert_allclose(angles(t,q,np.array([101,106,121])),[1.,3.])
    def test_pitch(self):
        from s2r_prefix.turns import rate,integrate
        t=np.arange(6)*100000000
        imu=np.zeros((6,10))
        a=.21
        imu[:,[5,7,9]]=[np.cos(a),np.sin(a/2),np.cos(a/2)]
        np.testing.assert_allclose(integrate(t,rate(imu),np.array([50000000,350000000,400000000])),np.degrees([.3,.05]))
