import unittest
import numpy as np
from s2r_headstart import slip as s


class Estimate(unittest.TestCase):
    def setUp(self):
        self.axis=np.tile([0.,1.,0.],(4,1))
        self.mid=np.tile([-2.,3.,.1],(4,1))
        self.edge=self.mid.copy()
        self.forward=np.array([1.,0.,0.])
        self.heights=np.array([.04,.03,.015,0.])
    def solve(self):
        return s.estimate(self.forward,self.axis,self.mid,self.edge,self.heights)
    def test_axial(self):
        modes,diag,speed=self.solve()
        self.assertEqual(tuple(modes),s.MODES)
        for k in ('mid','edge','low2'):
            np.testing.assert_allclose(modes[k],[2,0,0])
        np.testing.assert_allclose(modes['flat'],[2,-3,0])
        np.testing.assert_allclose(modes['legacy'],[2,-3,-.1])
        np.testing.assert_allclose(modes['zero'],0.)
        self.assertEqual(diag['rank'],1)
        self.assertTrue(diag['weak'])
        self.assertEqual(diag['bound'],0.)
    def test_pair(self):
        self.edge[:,0]=[2.,4.,6.,-1.]
        modes,diag,values=self.solve()
        self.assertEqual(modes['low2'][0],-2.5)
        self.assertEqual(modes['edge'][0],-3.)
        self.assertEqual(modes['mid'][0],2.)
        self.assertEqual(diag['bound'],3.5)
        np.testing.assert_array_equal(values,-self.edge[:,0])
    def test_flip(self):
        before=self.solve()[0]
        self.axis[1::2]*=-1
        for k,x in self.solve()[0].items():np.testing.assert_allclose(before[k],x)
    def test_yaw_rotation(self):
        self.forward=np.array([0.,1.,0.])
        self.axis[:]=[-1.,0.,0.]
        self.mid[:]=[-3.,-2.,.1];self.edge=self.mid.copy()
        v=self.solve()[0]
        np.testing.assert_allclose(v['mid'],[0,2,0])
        np.testing.assert_allclose(v['flat'],[3,2,0])
    def test_project(self):
        self.axis[0]=[.6,.8,0.]
        _,data,z=self.solve()
        self.assertEqual(data['rank'],2)
        self.assertFalse(data['weak'])
        self.assertAlmostEqual(z[0],4.25)
    def test_direction(self):
        self.axis[1]=[1.,0.,0.]
        with self.assertRaises(ValueError):self.solve()
    def test_vertical_axle(self):
        self.axis[0]=[0.,0.,1.]
        with self.assertRaises(ValueError):self.solve()
    def test_bad(self):
        self.edge[0,0]=np.nan
        with self.assertRaises(ValueError):self.solve()
    def test_force(self):
        self.assertEqual(s.weighted(np.array([0.,0.]),np.array([0.,1.])),None)
        self.assertAlmostEqual(s.weighted(np.array([2.,6.]),np.array([1.,3.])),7.**.5)
    def test_direction_weight(self):
        with self.assertRaises(ValueError):s.weighted(np.array([-1.,4.]),np.array([1.,2.]))

class Selection(unittest.TestCase):
    def setUp(self):
        self.rows=[dict(session='C',key=k,mode=m,peak_tilt=2.,sign_match=1,
                   **dict.fromkeys(s.METRICS,1.)) for k in s.TRAIN for m in s.MODES]
        self.adjust('legacy',abs_deg=.1)
        self.adjust('mid',abs_deg=.9)
        self.adjust('flat',abs_deg=.8)
    def adjust(self,mode,**changes):
        for r in self.rows:
            if r['mode']==mode:r.update(changes)
    def pick(self):return s.choose(self.rows)[0]
    def test_candidate(self):self.assertEqual(self.pick(),'flat')
    def test_tie(self):
        self.adjust('edge',abs_deg=.8)
        self.assertEqual(self.pick(),'edge')
    def test_admit(self):
        self.adjust('flat',abs_deg=.1,tilt=1.10001)
        self.assertEqual(self.pick(),'mid')
    def test_fallback(self):
        for m in s.MODES[2:]:self.adjust(m,sign_match=0)
        self.assertEqual(self.pick(),'flat')
    def test_peak(self):
        self.adjust('flat',peak_tilt=15.01)
        self.assertEqual(self.pick(),'mid')
    def test_missing(self):
        self.rows.pop()
        with self.assertRaises(ValueError):self.pick()
    def test_numeric(self):
        self.rows[0]['gyro']=np.nan
        with self.assertRaises(ValueError):self.pick()
    def test_duplicate(self):
        self.rows[-1]=self.rows[0]
        with self.assertRaises(ValueError):self.pick()
    def test_leak(self):
        self.rows[0]['session']='D'
        with self.assertRaises(ValueError):self.pick()

class Decision(unittest.TestCase):
    def setUp(self):
        self.old=dict(session='D',mode='zero',peak=8.,worst=2.,signs=4,**dict.fromkeys(s.METRICS,1.))
        self.new=dict(self.old,mode='mid',**dict.fromkeys(s.METRICS,.9))
        self.fit=dict(self.new,session='C',score=.9,admitted=True)
        self.axis=[1.]*16
    def result(self):return s.decide(self.fit,self.old,self.new,self.axis)['accept']
    def test_good(self):self.assertTrue(self.result())
    def test_axis(self):
        self.axis[5]=1.11
        self.assertFalse(self.result())
    def test_worst(self):
        self.new.update(worst=2.01)
        self.assertFalse(self.result())
    def test_changed(self):
        self.new.update(mode='flat')
        with self.assertRaises(ValueError):self.result()
    def test_bad_metric(self):
        self.new.update(gyro=1.)
        self.assertFalse(self.result())
    def test_bad_fit(self):
        self.fit.update(admitted=False)
        self.assertFalse(self.result())
