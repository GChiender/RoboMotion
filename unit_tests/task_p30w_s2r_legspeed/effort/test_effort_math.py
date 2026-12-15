import unittest
import numpy as np
from s2r_legspeed.effort_math import select,drive,step_parts,override
MS=10**6
class Check(unittest.TestCase):
    t=np.arange(6,dtype='i8')*2*MS
    def test_past(self):
        np.testing.assert_array_equal(select(self.t,self.t[3:]-1,2*MS),[1,2,3])
    def test_now(self):
        np.testing.assert_array_equal(select(self.t,self.t[3:],0),[3,4,5])
    def test_gap(self):
        with self.assertRaises(ValueError):select(self.t[[0,3]],self.t[1:],0)
    def test_unavailable(self):
        with self.assertRaises(ValueError):select(self.t,self.t,2*MS)
    def test_future(self):
        with self.assertRaises(ValueError):select(self.t,self.t,-2*MS)
    def test_pd(self):
        u=np.array([1.,2.,3.,4.,5.,100.])
        self.assertEqual(drive(u,2,3),-6.)
    def test_limit(self):
        u=np.array([[1.,2.,3.,4.,5.,5.]]*2)
        np.testing.assert_array_equal(drive(u,np.array([2.,0]),np.array([3.,-2.])),[-5.,5.])
    def test_torque_short(self):
        got=override('read20',19*MS,np.ones(16),np.full(16,4.),np.full(16,2.))
        np.testing.assert_array_equal(got,np.r_[[4.]*12,[1.]*4])
    def test_torque_pd(self):
        got=override('pd20',-MS,np.ones(16),np.full(16,4.),np.full(16,2.))
        np.testing.assert_array_equal(got,np.r_[[2.]*12,[1.]*4])
    def test_torque_after(self):
        got=override('read20',20*MS,np.ones(16),np.full(16,4.),np.full(16,2.))
        np.testing.assert_array_equal(got,np.ones(16))
    def test_torque_refuse(self):
        with self.assertRaises(ValueError):override('free',MS,np.ones(16),np.ones(16),np.ones(16))
    def test_inertia(self):
        parts=step_parts(np.array([[2.,1.],[1.,3.]]),np.array([100.,0.]),np.eye(2))
        np.testing.assert_allclose(parts,np.linalg.inv([[2.05,1.],[1.,3.]])*.0005)
    def test_nonfinite(self):
        with self.assertRaises(ValueError):step_parts(np.eye(2),np.zeros(2),np.diag([0.,np.nan]))
