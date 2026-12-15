import unittest
import numpy as np
from s2r_dispatch import crouch_real as r

class TestComparison(unittest.TestCase):
    def test_resample(self):
        clock=np.array([2,6,12],dtype='i8')+1_796_000_000_000_000_000
        y=np.array([[0.,10.],[4.,6.],[1.,0.]])
        t=clock[0]+np.array([2,4,6])
        np.testing.assert_allclose(r.interp(clock,y,t),[[2.,8.],[4.,6.],[3.,4.]])
        with self.assertRaises(ValueError):r.interp(clock,y,t-4)

    def test_legs(self):
        self.assertAlmostEqual(r.rms(np.array([[0.,1.],[0.,-1.]]))[1],1.)
