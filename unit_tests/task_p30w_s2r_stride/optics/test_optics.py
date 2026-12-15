import unittest
import numpy as np
from s2r_stride import optics_math as opt

class Optics(unittest.TestCase):
    def test_fold(self):
        self.assertAlmostEqual(opt.fold(6.4,10),3.6,places=8)
        self.assertAlmostEqual(opt.fold(2.1,10),2.1,places=8)
        self.assertAlmostEqual(opt.fold(14,10),4,places=8)
    def test_fold_invalid(self):
        for f,fs in [(-1,10),(1,0),(1,np.inf),(np.nan,10)]:
            with self.assertRaises(ValueError):opt.fold(f,fs)

    def test_pair_clock(self):
        t=1797070085674092462+np.arange(40,dtype=np.int64)*5000000
        x=np.c_[np.ones(40),np.arange(40),np.arange(40)*2]
        a=t[:2]+1000001
        b=t[20:22]+1234509
        avg=opt.mean_rate(t,x,a,b)
        expected=np.array([10,11])+(1000001+1234509)/10000000
        np.testing.assert_allclose(avg[:,1],expected,rtol=0,atol=2e-13)
        np.testing.assert_allclose(avg[:,0],1,rtol=0,atol=1e-13)

    def test_no_interpolation_of_gap(self):
        t=np.arange(30,dtype=np.int64)*5000000
        x=np.ones((30,3))
        for k in [np.delete(t,10),t[::-1],t.astype(float)]:
            with self.assertRaises(ValueError):opt.mean_rate(k,x[:len(k)],t[:1],t[20:21])
        for a,b in [(-1,1),(1,1),(1,t[-1]+1)]:
            with self.assertRaises(ValueError):opt.mean_rate(t,x,np.array([a]),np.array([b]))

    def test_harmonic(self):
        sec=np.arange(70)/10+.001*np.sin(np.arange(70))
        observed=np.c_[np.cos(sec*2*np.pi*6.4),np.sin(sec*2*np.pi*6.4)]
        self.assertAlmostEqual(opt.peak(sec,observed,4.8),3.6,delta=.03)
        m=np.arange(len(sec))%8!=0
        self.assertAlmostEqual(opt.peak(sec[m],observed[m],4.8),3.6,delta=.03)

    def test_not_identified(self):
        self.assertIsNone(opt.peak(np.arange(60)/10,np.ones((60,2)),4.8))
        self.assertIsNone(opt.peak(np.arange(7)/10,np.arange(7)[:,None],4.8))
        with self.assertRaises(ValueError):opt.peak(np.arange(40)[::-1],np.ones((40,2)),4.8)

    def test_reject_band(self):
        t=np.arange(2001,dtype=np.int64)*5000000
        x=np.cos(t[:,None]*1e-9*2*np.pi*np.array([6.4,2.1,4.3]))
        z=opt.omit(t,x,5.5,7.5)
        np.testing.assert_allclose(z[:,0],0,atol=1.e-10)
        np.testing.assert_allclose(z[:,1:],x[:,1:],atol=1.e-10)
        x[0,0]=np.nan
        with self.assertRaises(ValueError):opt.omit(t,x,5.5,7.5)

    def test_centering(self):
        a=np.arange(18.).reshape(6,3)
        r=opt.metrics(a,a+[1,2,3])
        self.assertAlmostEqual(r['centered_rmse'],0)
        self.assertAlmostEqual(r['alignment'],1)
        self.assertAlmostEqual(r['rmse'],np.sqrt(14/3))
        self.assertIsNone(opt.metrics(a,np.ones_like(a))['alignment'])

class Harmonics(unittest.TestCase):
    def test_exact_average(self):
        a=np.array([0.,.1,.201])
        b=a+.1
        f=6.4
        A=opt.design(a,b,[f])
        exact=(np.sin(2*np.pi*f*b)-np.sin(2*np.pi*f*a))/(2*np.pi*f*(b-a))
        np.testing.assert_allclose(A[:,2],exact,rtol=0,atol=1.e-13)

    def test_stereo_alias(self):
        a=np.arange(69)/10.
        b=a+.1
        f=6.4
        exact=lambda x:((np.sin(2*np.pi*f*(x+.1))-np.sin(2*np.pi*f*x))/(2*np.pi*f*.1))[:,None]
        u=opt.transfer(a,b,exact(a),a,b,[10-f])
        np.testing.assert_allclose(u,exact(a),rtol=0,atol=2e-13)
        u=opt.transfer(a,b,exact(a),a+.005,b+.005,[10-f])
        v=opt.transfer(a,b,exact(a),a+.005,b+.005,[f])
        np.testing.assert_allclose(v,exact(a+.005),rtol=0,atol=2e-13)
        self.assertGreater(np.std(u-exact(a+.005)),.05)

    def test_rank(self):
        a=np.arange(69)/10.
        b=a+.1
        with self.assertRaises(ValueError):opt.transfer(a,b,a[:,None],a,b,[3.6,6.4])
        with self.assertRaises(ValueError):opt.design(a,a,[3.6])
