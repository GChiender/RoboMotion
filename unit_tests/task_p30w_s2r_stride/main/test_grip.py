import unittest
import numpy as np
from types import SimpleNamespace
from s2r_stride import grip

class Check(unittest.TestCase):
    def test_pair(self):
        # Equal frame weight, not equal series weight.
        data={'CL2':[0,1,2,3,4],'CL3':[99],'CR1':[99],'CR2':[99]}
        self.assertEqual(grip.pool(data),3.5)
        with self.assertRaises(ValueError):grip.pool(dict(data,D12=[7]))
        for bad in [[],[-1],[np.nan]]:
            with self.assertRaises(ValueError):grip.pool(dict(data,CL2=bad))
    def test_ratio_limits(self):
        for value in [-1,False,24,0.5]:
            with self.assertRaises(ValueError):grip.parameters(value)
        self.assertEqual(grip.parameters(0),(100.,.7))
    def test_reference(self):
        r=[dict(subject=0,error=.2),dict(subject=1,error=.12),dict(subject=2,error=.11)]
        self.assertEqual(grip.nearest(r,.18),0)
        self.assertEqual(grip.nearest(r,.12),1)
        with self.assertRaises(ValueError):grip.nearest(r+[r[0]],.1)
