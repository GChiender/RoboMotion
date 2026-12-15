import struct
from unittest import TestCase
from s2r_endtour import packets as p
class Wire(TestCase):
    def test_three_clocks(self):
        imu=lambda t:struct.pack('<4sBBHQbqbq3dbq3dbq4d',b'LOCD',1,0,0,p.SCHEMA['imu'],1,40,1,40,0,0,0,1,t,0,0,0,1,40,1,0,0,0)
        self.assertEqual(p.valid(imu(40),'imu'),40)
        for raw in [imu(41),imu(40)[:-1],b' '+imu(40)[1:]]:
            with self.assertRaises(ValueError):p.valid(raw,'imu')
    def test_hand(self):
        cmd=lambda t,y:struct.pack('<4sBBHQbq3d',b'LOCD',1,0,0,p.SCHEMA['cmd'],1,t,0,0,y)
        self.assertEqual(p.valid(cmd(7,2),'cmd'),7)
        for a in [cmd(0,3),cmd(9,float('inf'))]:
            with self.assertRaises(ValueError):p.valid(a,'cmd')
    def test_pair(self):
        self.assertEqual(p.anomaly([5,4000005,8000006,11],4),(1,1,4000001))
        self.assertEqual(p.anomaly([1],10),(0,0,0))
