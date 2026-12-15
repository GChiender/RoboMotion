import unittest
import numpy as np
from s2r_firstdiv.long_math import measurements,onset,direction,act
MS=10**6
class Drift(unittest.TestCase):
    def setUp(self):
        self.b=2**60
        self.t=self.b+np.arange(1,28)*5*MS
        self.h=np.where(self.t>=self.b+40*MS,.03,-.02)
        self.cmd=np.zeros((16,6))
        self.cmd[:,3:5]=[5.,2.]
        self.cmd[:,5]=10.
        self.cmd[:,2]=1.
        self.s=np.zeros(16)
        self.limit=np.full(16,12.)
    def test_exact_window(self):
        self.assertEqual(onset(self.t,self.h,self.b,.021,10,140),(40.,40.))
    def test_transient(self):
        self.h[9:]=0
        self.assertEqual(onset(self.t,self.h,self.b,.001,10,140),(0.,5.))
    def test_short_tail(self):
        self.h[:23]=0
        with self.assertRaises(ValueError):measurements(self.t,self.h,self.b,10,220)
    def test_gap(self):
        self.t[-1]+=15*MS
        with self.assertRaises(ValueError):measurements(self.t,self.h,self.b,10,140)
    def test_nonfinite(self):
        self.h[-1]=np.nan
        with self.assertRaises(ValueError):measurements(self.t,self.h,self.b,10,140)
    def test_reverse(self):
        self.t[8]=self.t[7]
        with self.assertRaises(ValueError):measurements(self.t,self.h,self.b,10,140)
    def test_last(self):
        self.h[:23]=0
        self.h[15:23]=.1
        self.assertEqual(onset(self.t,self.h,self.b,.05,10,140),(80.,None))
    def test_opposite(self):
        self.h[:23]=0
        self.h[::2]=.05
        self.h[1::2]=-.05
        self.assertEqual(onset(self.t,self.h,self.b,.04,10,140),(0.,5.))
    def test_inclination(self):
        a=np.array([[0.,.5,np.sqrt(.75)],[-.5,0.,np.sqrt(.75)]])
        z=direction(a)
        self.assertEqual(z.shape,(2,2))
        np.testing.assert_allclose(z,[[30,0],[0,30]],atol=1.e-12)
    def test_units(self):
        y=act(self.cmd,self.s,self.s,np.ones(16),self.limit)
        np.testing.assert_array_equal(y[:12],2.)
        np.testing.assert_array_equal(y[12:],3.)
    def test_pd(self):
        y=act(self.cmd,np.ones(16),self.s,self.s,self.limit)
        np.testing.assert_array_equal(y,-4.)
    def test_saturate(self):
        self.limit[2]=2.
        y=act(self.cmd,self.s,self.s,np.arange(16)*100,self.limit)
        self.assertEqual(y[2],2.)
        self.assertEqual(y[3],10.)
        self.assertEqual(y[-1],10.)
