import unittest
import numpy as np
from s2r_isolation import brake as b

class TestHold(unittest.TestCase):
    def setUp(self):
        self.t=np.zeros((4,6))
        self.t[:,4]=5
        self.t[:,2]=.01
        self.t[:,5]=20

    def test_hold(self):
        self.assertTrue(b.hold(self.t))
    def test_nonzero(self):
        self.t[0,1]=1e-14
        self.assertFalse(b.hold(self.t))
    def test_partial(self):
        self.t[3,4]=3
        self.assertFalse(b.hold(self.t))
    def test_stiff(self):
        self.t[2,3]=1.
        self.assertFalse(b.hold(self.t))
    def test_invalid(self):
        for t in (self.t[:3],self.t*np.nan):
            with self.assertRaises(ValueError):b.hold(t)

class TestSelect(unittest.TestCase):
    def setUp(self):
        self.r={k:dict(arm=k,peak=2.,d7=3.,d8=-2.,**dict.fromkeys(b.METRICS,1.)) for k in b.GRID}
        self.r['J03_g085'].update(d7=.2,d8=-.4)
        self.r['J10_g055'].update(d7=1.,d8=-1.)
    def result(self):return b.choose(list(self.r.values()))[0]
    def test_absolute(self):self.assertEqual(self.result(),'J03_g085')
    def test_over(self):
        self.r['J03_g085']['gyro']=1.10000001
        self.assertEqual(self.result(),'J10_g055')
    def test_boundary(self):
        self.r['J03_g085'].update(wheel=1.1,peak=15.)
        self.assertEqual(self.result(),'J03_g085')
    def test_peak(self):
        self.r['J03_g085']['peak']=15.01
        self.assertEqual(self.result(),'J10_g055')
    def test_tie(self):
        self.r['J00_g085'].update(d7=.2,d8=-.4)
        self.assertEqual(self.result(),'J00_g085')
    def test_invalid(self):
        self.r['J03_g085']['wheel']=np.nan
        with self.assertRaises(ValueError):self.result()
    def test_extra(self):
        self.r[b.BASE]['d9']=1.
        with self.assertRaises(ValueError):self.result()
    def test_missing(self):
        del self.r['J03_g085']
        with self.assertRaises(ValueError):self.result()
    def test_duplicate(self):
        with self.assertRaises(ValueError):b.choose([*self.r.values(),self.r[b.BASE]])
    def test_no_feasible(self):
        for k in self.r:
            if k!=b.BASE:self.r[k]['peak']=16
        self.assertEqual(self.result(),'J03_g085')

from s2r_isolation.brake_report import accept

class TestDecision(unittest.TestCase):
    def setUp(self):
        self.old=dict.fromkeys((*b.METRICS,'peak'),1.)
        self.old['end_deg']=-5.
        self.new=dict(self.old,end_deg=-4.)
        self.e0=[1.,-1.,3.,-2.]
        self.e1=[1.,-.5,2.,-2.]
        self.x=np.ones(16)
        self.entry=True
    def decision(self):
        return accept(self.entry,self.old,self.new,self.e0,self.e1,np.ones(16),self.x)

    def test_shared(self):
        self.x[0]=1.1
        self.assertTrue(self.decision())
    def test_reject_admission(self):
        self.entry=False
        self.assertFalse(self.decision())
    def test_tail(self):
        self.e1[2:]=self.e0[2:]
        self.assertFalse(self.decision())
    def test_sign(self):
        self.e1[-1]=-2.01
        self.assertFalse(self.decision())
    def test_worse_axis(self):
        self.x[-1]=1.10001
        self.assertFalse(self.decision())
    def test_end(self):
        self.new['end_deg']=5.1
        self.assertFalse(self.decision())
    def test_incomplete(self):
        self.x=self.x[:-1]
        with self.assertRaises(ValueError):self.decision()
    def test_nonfinite(self):
        self.e1[0]=np.nan
        with self.assertRaises(ValueError):self.decision()
