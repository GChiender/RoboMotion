import unittest
import numpy as np
from s2r_refuge import optic_math as m


class Clock(unittest.TestCase):
    def setUp(self):
        self.seq=np.arange(120)
        self.clean=self.seq*100_400_000 + 500_000_000_000
        self.stamps=self.clean-(self.clean % 4_000_000)
        self.idx=np.arange(20,len(self.seq))

    def offsets(self):
        return m.corrections(self.seq,self.stamps,self.idx,100.4,21)

    def test_previous(self):
        a=self.offsets()
        self.stamps[75:]+=500_000
        np.testing.assert_array_equal(a[self.idx<75],self.offsets()[self.idx<75])

    def test_regular(self):
        self.stamps=self.clean
        np.testing.assert_allclose(self.offsets(),0,atol=1e-9)

    def test_gaps(self):
        self.seq[37:]+=1
        a=self.offsets()
        np.testing.assert_array_equal(np.isnan(a),(self.idx>=37)&(self.idx<57))
        self.stamps[85:]+=30_000_000
        self.assertTrue(np.isnan(self.offsets()[85-20]))

    def test_no_wrap(self):
        a=m.corrections(self.seq,self.stamps,np.arange(120),100.4,21)
        self.assertTrue(np.all(np.isnan(a[:20])))
        self.assertTrue(np.all(np.isfinite(a[20:])))

    def test_quantized(self):
        raw=np.diff(self.stamps[self.idx])*1e-6
        sm=raw+np.diff(self.offsets())
        true=np.diff(self.clean[self.idx])*1e-6
        score=m.compare(true,raw,sm)
        self.assertLess(score['smooth_rmse'],.1*score['raw_rmse'])
        self.assertAlmostEqual(score['beta'],1.05,places=4)
        other=m.compare(raw,raw,sm)
        self.assertEqual(other['beta'],0)
        self.assertGreater(other['smooth_rmse'],other['raw_rmse'])

    def test_zero(self):
        x=np.zeros(5)
        self.assertIsNone(m.compare(x,x,x)['beta'])
        with self.assertRaises(ValueError):
            m.compare(x,x,x[:3])
        with self.assertRaises(ValueError):
            m.compare(x,x,x*np.nan)

    def test_motion(self):
        t=np.arange(41)*5.
        w=np.tile([0,0,np.pi/2],(41,1))
        start=np.array([0,20,42.3])
        ans=m.integrate(t,w,start,start+100.)
        np.testing.assert_allclose(ans[:,2],9.)
        with self.assertRaises(ValueError):
            m.integrate(t,w,start,start+160.)
        with self.assertRaises(ValueError):
            m.integrate(t[::2],w[::2],start,start+100.)

class Replay(unittest.TestCase):
    def test_multi_frame_scan(self):
        from s2r_reserve.cam_math import Integral
        from s2r_refuge.optic_audit import replay, GRID
        seq=np.arange(64)
        h=np.zeros((6,len(seq)),dtype=np.int64)
        h[0]=seq
        h[1]=seq*100_000_000
        idx=seq[40:]
        t=np.arange(len(idx))*100.+100.
        g=np.arange(0.,t[-1]+85,5)
        w=np.tile([0,0,np.pi/2],(len(g),1))
        z=np.tile([0,0,9.],(len(idx)-1,1))
        d=dict(event="synthetic",cam="video0",history=h,idx=idx,integral=Integral(g,w),
               seq=idx,g=g,w=w,t=t,z=z,points=np.ones(len(t)))
        rows,error,curves=replay(d,100.)
        self.assertLess(error,1e-8)
        self.assertEqual(len(rows),len(idx)-1)
        self.assertEqual(curves[0].shape,(len(idx)-1,len(GRID)))
        np.testing.assert_allclose(curves[21],9.)


class NegativeControl(unittest.TestCase):
    def test_no_wrap(self):
        from s2r_refuge.optic_control import shifted
        h=np.zeros((6,80),dtype=np.int64)
        h[0]=np.arange(80)
        h[1]=h[0]*100_000_000
        h[1,30]+=2_000_000
        v=shifted(h,np.arange(18,40),100.,[0,1,4])
        self.assertEqual(v.shape,(3,22))
        self.assertTrue(np.isnan(v[2,:6]).all())
        np.testing.assert_allclose(v[0,2:-1],v[1,3:])
        with self.assertRaises(ValueError):
            shifted(h,np.arange(18,40),100.,[-1])

    def test_bad_uncertainty_history(self):
        from s2r_refuge.optic_control import shifted
        h=np.zeros((6,60),dtype=np.int64)
        h[0]=np.arange(60)
        h[1]=h[0]*100_000_000
        h[4,25]=1_000_001
        self.assertTrue(np.array_equal(
            np.isnan(shifted(h,np.array([20,25,45,46,47]),100.,[0])[0]),
            np.array([False,True,True,False,False])))
