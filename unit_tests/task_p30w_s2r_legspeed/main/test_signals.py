import unittest
import numpy as np
from s2r_legspeed.signals import *
class Timing(unittest.TestCase):
    def setUp(self):
        self.a=np.arange(550*12*3,dtype=float).reshape(-1,12,3)
        self.a[10:13]=self.a[9]
        self.a[266:269]=self.a[265]
    def test_repeats(self):
        self.assertEqual(np.flatnonzero(repeated(self.a)).tolist(),[10,11,12,266,267,268])
    def test_mixed(self):
        self.a[11,3,1]+=1
        self.assertFalse(repeated(self.a)[11])
    def test_before_next(self):
        self.assertIsNone(phase(repeated(self.a[:269])))
        self.assertEqual(phase(repeated(self.a[:270])),266)
    def test_bad_cadence(self):
        self.a[310:313]=self.a[309]
        self.assertIsNone(phase(repeated(self.a)))
    def test_held(self):self.assertEqual(indices(np.arange(521,527),266).tolist(),[521,521,521,521,525,526])
    def test_no_anchor(self):self.assertEqual(indices(np.arange(3),None).tolist(),[0,1,2])
    def test_backward(self):
        with self.assertRaises(ValueError):indices(np.arange(4),37)
    def test_finite(self):
        self.a[11,1,0]=np.nan
        with self.assertRaises(ValueError):repeated(self.a)
    def test_width(self):
        with self.assertRaises(ValueError):repeated(self.a[:,:11])
    def test_velocity(self):
        x=lowpass(np.array([[0.,0.],[1.,1.],[1.,1.]]),np.array([0.,.5]),.5)
        np.testing.assert_allclose(x,[[0,0],[1,1-np.exp(-1)],[1,1-np.exp(-2)]])
    def test_future(self):
        a=np.ones((12,1));b=a.copy();b[5:]=2
        np.testing.assert_array_equal(lowpass(a,np.array([.001]),.001)[:5],lowpass(b,np.array([.001]),.001)[:5])
    def test_negative(self):
        with self.assertRaises(ValueError):lowpass(np.ones((5,1)),np.array([-1.]),.01)
    def test_constant_acceleration(self):
        t=np.arange(101,dtype='i8')*2000000
        v=t[:,None]*1e-9
        np.testing.assert_allclose(tau_fit(t,.5*v**2+.003*v,v,np.zeros(101,bool)),[.003],atol=1e-11)
    def test_do_not_fit_frozen(self):
        t=np.arange(101,dtype='i8')*2000000
        v=t[:,None]*1.e-9
        with self.assertRaises(ValueError):tau_fit(t,.5*v**2,v,np.ones(101,bool))
    def test_unobservable(self):
        with self.assertRaises(ValueError):tau_fit(np.arange(50)*2000000,np.ones((50,1)),np.zeros((50,1)),np.zeros(50,bool))
