import unittest,numpy as np
from s2r_wheelphase.speed_math import *
class Time(unittest.TestCase):
    def setUp(self):
        self.t=np.array([0,5,15])*MS+1797099238997726400
        self.a=np.array([[1.,-1],[1.,-1],[3.,-1]])
        self.q=np.array([self.t[0]+MS,self.t[-1]-5*MS],dtype='i8')
    def test_linear(self):
        np.testing.assert_allclose(integral(self.t,self.a,self.q),[[.001,-.001],[.0125,-.01]])
    def test_endpoint(self):
        np.testing.assert_allclose(integral(self.t,self.a,self.t)[-1],[.025,-.015])
    def test_future(self):
        self.q[-1]+=6*MS
        with self.assertRaises(ValueError):integral(self.t,self.a,self.q)
    def test_gap(self):
        self.t[2]+=1
        with self.assertRaises(ValueError):integral(self.t,self.a,self.q)
    def test_bad(self):
        self.a[0,0]=np.nan
        with self.assertRaises(ValueError):integral(self.t,self.a,self.q)
    def test_reverse(self):
        with self.assertRaises(ValueError):integral(self.t,self.a,self.q[::-1])
    def test_noninteger(self):
        with self.assertRaises(ValueError):integral(self.t,self.a,self.q.astype(float))
    def test_turn(self):
        a=2**-.5
        np.testing.assert_allclose(heading(np.array([[a,0,0,a]]),np.array([[1.,0]])),[[0.,-1.]],atol=1e-14)
    def test_zero_quat(self):
        with self.assertRaises(ValueError):heading(np.zeros((1,4)),np.zeros((1,2)))
    def test_windows(self):
        a,b=block(np.arange(41)*2*MS,0,80*MS+1,40)
        np.testing.assert_equal(a,[0,20]);np.testing.assert_equal(b,[20,40])
    def test_end_exclusion(self):
        a,b=block(np.arange(41)*2*MS,0,80*MS,40)
        np.testing.assert_equal(a,[0]);np.testing.assert_equal(b,[20])
    def test_missing(self):
        with self.assertRaises(ValueError):block(np.arange(41)*5*MS,0,201*MS,40)
