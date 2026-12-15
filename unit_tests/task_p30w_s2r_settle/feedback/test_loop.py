import unittest,numpy as np
from s2r_settle import loop as l
class Loop(unittest.TestCase):
    values=dict(hip=2,thigh=3,calf=2,wheel=0,rp=-2,yaw=0)
    def test_older_velocity(self):
        a=l.ages(self.values,'both')
        self.assertEqual(a['v'],(6,7,6,4))
        self.assertEqual(a['q'],(4,4,4,4))
        self.assertEqual((a['down'],a['gyro']),(12,(10,10,10)))
    def test_reverse_but_causal(self):
        a=l.ages(self.values,'reverse')
        self.assertEqual(a['v'],(4,4,4,4))
        self.assertEqual(a['q'],(6,7,6,4))
        self.assertEqual((a['down'],a['gyro']),(10,(12,12,10)))
    def test_bad_lag(self):
        for x in [11,-15,1.5,None]:
            with self.assertRaises(Exception):l.ages(dict(self.values,calf=x),'both')
    def test_no_split_orientation(self):
        with self.assertRaises(Exception):l.ages(dict(self.values,yaw=-4),'both')
    def test_stock(self):
        self.assertEqual(l.ages(self.values,'stock'),dict(q=(4,)*4,v=(4,)*4,down=10,gyro=(10,)*3))
    def test_joint_ablation(self):
        self.assertEqual(l.ages(self.values,'imu')['down'],12)
        self.assertEqual(l.ages(self.values,'joint')['down'],10)
        self.assertEqual(l.ages(self.values,'imu')['v'],(4,)*4)
        self.assertEqual(l.ages(self.values,'joint')['v'],(6,7,6,4))
