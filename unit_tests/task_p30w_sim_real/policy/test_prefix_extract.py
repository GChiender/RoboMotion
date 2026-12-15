import unittest
import numpy as np
from prefix_extract import overlap


class Prefix(unittest.TestCase):
    def setUp(self):
        a={'joint_names':np.array(['one'])}
        for i,(p,label) in enumerate([('', 'state_order'),('raw_imu_','raw_imu_order'),('raw_target_','raw_target_order')]):
            a[p+'mono_ns']=np.array([10,20,30])+i
            a[p+'send_ns']=np.array([100,110,120])+i
            a[label]=np.arange(3)*3+i
            a[p.rstrip('_') or 'q']=np.arange(3).reshape(3,1)
        b={k:(v[1:].copy() if k!='joint_names' else v.copy()) for k,v in a.items()}
        for k,v in b.items():
            if k.endswith('order'): v-=3
        self.a,self.b=a,b

    def test_half_open(self):
        self.b['raw_imu'][1]=123
        self.assertEqual(overlap(self.a,self.b,20,30).get('order_offset'),3)

    def test_missing(self):
        with self.assertRaises(ValueError):
            overlap(self.a,self.b,15,19)

    def test_bad(self):
        for k in self.b:
            with self.subTest(k=k):
                x={n:v.copy() for n,v in self.b.items()}
                x[k][0]=99
                with self.assertRaises(ValueError):
                    overlap(self.a,x,20,30)
