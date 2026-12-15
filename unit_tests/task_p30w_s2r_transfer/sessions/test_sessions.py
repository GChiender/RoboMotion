import struct
import unittest
import numpy as np
from s2r_transfer import sessions as s

def packet(schema,t=123):
    return struct.pack('<4sBBHQbq',b'LOCD',1,0,0,schema,1,t)

class Sessions(unittest.TestCase):
    def test_imu_carries_three_consistent_clocks(self):
        b=packet(0x0a7fd2381b9a3715)+struct.pack('<bq3dbq3dbq4d',1,123,1,2,3,1,123,4,5,6,1,123,0,0,0,1)
        self.assertEqual(s.decode('imu',b),(123,tuple([1,2,3,4,5,6,0,0,0,1])))
        with self.assertRaises(ValueError):
            s.decode('imu',b[:26]+bytes([124])+b[27:])

    def test_serialized_mit_order(self):
        names=[f'{leg}_{part}_joint' for leg in ('RR','FR','RL','FL') for part in ('foot','calf','thigh','hip')]
        def make(ns):
            return (packet(0xaad60186e8dfb393)+bytes([16])+
                b''.join(struct.pack('<I',len(n))+n.encode() for n in ns)+struct.pack('<96d16h',*range(112)))
        t,v=s.decode('target',make(names))
        self.assertEqual(t,123)
        np.testing.assert_array_equal(v,np.arange(112).reshape(7,16).T[::-1])
        with self.assertRaises(ValueError):
            s.decode('target',make(names[:8]*2))

    def test_limits(self):
        for b,h,ok in [(4_000_000,20_000_000,True),(4_000_001,9,False),(1_000_000,20_000_001,False),(0,1,False)]:
            result=s.gaps('state',np.array([0,b]),np.array([0,h]))
            self.assertEqual(len(result)==0,ok)

    def test_source_identity(self):
        z=dict(device='P30W-C0-HW0D3',urdf_sha256='9806f99efa7ed5eb1b167761ef654482e6a731e8eacafa6d59b3c80cf23a07a6',
               capture_id='30296c7b8cda44bfb0418b586a2fd281',source_kind='real')
        self.assertTrue(s.match('A0',z))
        for k in z:
            self.assertFalse(s.match('A0',dict(z,**{k:'changed'})))
