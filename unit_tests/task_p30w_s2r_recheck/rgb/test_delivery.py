import unittest
from s2r_recheck.rgb_report import audit_imu, min_skew, use

class Envelope(unittest.TestCase):
    def test_frozen(self):
        import struct
        def imu(t,q=1):
            return struct.pack('<4sBBHQbqbq3dbq3dbq4d',b'LOCD',1,0,0,0xa7fd2381b9a3715,1,t,1,t,1,0,0,1,t,0,0,0,1,t,0,0,0,q)
        self.assertEqual(audit_imu([imu(i*5000000) for i in range(1,21)])['max_repeat_ns'],95000000)
        with self.assertRaises(ValueError):audit_imu([imu(i*5000000) for i in range(1,22)])
        with self.assertRaises(ValueError):audit_imu([imu(1,0)])
    def test_pair_scope(self):
        x=[dict(boot=0,batch=q,camera='video0',board_ns=t) for q,t in enumerate([5,105])]
        y=[dict(boot=0,batch=q,camera='video2',board_ns=t) for q,t in enumerate([13,113])]
        self.assertEqual(min_skew(x+y),92)
    def test_conservative_age(self):
        self.assertTrue(use(250000000,True,0))
        self.assertFalse(use(250000000,True,1))
        self.assertFalse(use(1,False,0))
