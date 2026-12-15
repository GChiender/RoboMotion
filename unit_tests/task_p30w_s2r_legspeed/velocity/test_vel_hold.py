import numpy as np
import unittest
from s2r_legspeed.vel_hold import held,profile,forecast,lattice,MS

class Early(unittest.TestCase):
    def setUp(self):
        n=1500
        self.t=1797041096069370951+np.arange(n)*2*MS
        self.x=np.broadcast_to(np.arange(n)[:,None,None],(n,16,8)).astype(float).copy()
        for i in range(50,n,256):
            self.x[i:i+3,np.arange(16)%4!=3,:3]=self.x[i-1,np.arange(16)%4!=3,:3]
        self.cut=1024
    def calc(self):
        return forecast(self.t,self.x,self.cut)
    def test_forecast(self):self.assertEqual(self.calc()[0],50)
    def test_distance(self):
        self.assertEqual(self.calc()[1].tolist(),[50,306,562,818])
    def test_previous(self):
        self.x[self.cut:]=np.nan
        self.assertEqual(self.calc()[0],50)
    def test_partial(self):
        self.cut=1076
        self.assertEqual(self.calc()[0],254)
    def test_shift(self):
        self.cut=1075
        self.assertEqual(self.calc()[0],255)
    def test_short(self):
        self.cut=1023
        with self.assertRaises(ValueError):self.calc()
    def test_nan(self):
        self.x[11,2,1]=np.nan
        with self.assertRaises(ValueError):self.calc()
    def test_gap(self):
        self.t[100:]+=2100000
        with self.assertRaises(ValueError):self.calc()
    def test_held(self):
        same=held(self.x)
        self.assertEqual(same[:,0].sum(),18)
        self.assertFalse(same[:,3].any())
        self.assertFalse(same[0].any())
    def test_temp(self):
        self.x[:,:,:][:,:,3:]=99
        self.assertTrue(held(self.x)[50,0])
    def test_tau(self):
        self.x[50,0,2]+=1
        self.assertFalse(held(self.x)[50,0])
    def test_sequence(self):
        for d in [0,1,254,255]:
            np.testing.assert_array_equal(np.flatnonzero(profile(300,d)),np.flatnonzero((np.arange(300)-d)%256<3))
    def test_invalid(self):
        with self.assertRaises(ValueError):profile(100,-1)
    def test_empty(self):
        self.x[:]=0
        with self.assertRaises(ValueError):self.calc()
    def test_mixed(self):
        self.x[305:310,0,2]=np.arange(5)
        with self.assertRaises(ValueError):self.calc()
    def test_coded(self):
        self.assertEqual(lattice(.02+np.array([1.,1.,4.,8.,12.])/65536),(4,3.,1.))
    def test_constant(self):
        self.assertEqual(lattice(np.ones(10)),(1,None,None))
    def test_nonlattice(self):
        with self.assertRaises(ValueError):lattice(np.array([0.,.00002,.0015]))
    def test_fields(self):
        with self.assertRaises(ValueError):held(self.x[:,1:])
