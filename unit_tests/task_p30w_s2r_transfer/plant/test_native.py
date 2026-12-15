import unittest
import numpy as np
from s2r_transfer import native_trace as n
class TestNative(unittest.TestCase):
    def test_effective(self):
        self.assertTrue(callable(getattr(n,'validate',None)))
        samples=dict(t_ns=np.array([5,7,10]),dq=np.ones((3,16)),joint_names=n.s.dyn.JOINTS,
                     effective_command_index=np.array([[0]*16,[0]*16,[1]*16]))
        args=np.array([0,8]),np.full(16,1)
        n.validate(samples,*args)
        for key,val in [('dq',np.zeros((3,15))),('joint_names',samples['joint_names'][::-1]),
                        ('effective_command_index',np.zeros((3,16))),('t_ns',np.array([5,10,7]))]:
            with self.assertRaises(Exception):
                n.validate(dict(samples,**{key:val}),*args)
