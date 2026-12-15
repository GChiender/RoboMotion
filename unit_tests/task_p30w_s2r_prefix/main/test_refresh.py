import unittest
import numpy as np
from s2r_prefix import refresh as s
from s2r_contact.policy import Hold
class Feedforward(unittest.TestCase):
    def test_held_wheels(self):
        x=np.arange(96.,dtype=float).reshape(16,6)
        w=x.copy()
        angles=np.array([12.,-12.,0.,0.])
        anchor=angles+.1
        y=s.interleave(x,Hold(anchor),angles,False)
        np.testing.assert_allclose(y[12:,2],.1*s.prior.CFG['cutoff_kp'])
        w[12:,2]=y[12:,2]
        np.testing.assert_array_equal(w,y)
        np.testing.assert_array_equal(x,np.arange(96.).reshape(16,6))
    def test_walk(self):
        u=np.ones((16,6))
        self.assertIs(s.interleave(u,Hold(),np.zeros(4),True),u)
    def test_clip(self):
        out=s.interleave(np.ones((16,6)),Hold(np.zeros(4)),np.array([-50.,20.,-9.,6.]),False)
        np.testing.assert_allclose(out[12:,2],np.array([12.5,-12.5,9.,-6.])*s.prior.CFG['cutoff_kp'])
