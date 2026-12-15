import unittest
import numpy as np
from s2r_handoff import wheel as w
class Observation(unittest.TestCase):
    def test_interior_saturation(self):
        q=np.array([[0,0],[12.499,1.],[0,2.]])
        np.testing.assert_array_equal(w.valid(q,2),[[False,True]])
    def test_sign(self):
        t=np.arange(1000)*.002
        q=(100*t*t)[:,None]
        v=(200*(t-.00125))[:,None]
        mask,e=w.curve(t,q,v,10)
        self.assertEqual(w.OFFSETS[e[:,0].argmin()],1.25)
        self.assertLess(e[:,0].min(),1e-10)
    def test_bad_clock(self):
        with self.assertRaises(ValueError):w.curve(np.array([0,.002,.002]),np.ones((3,4)),np.ones((3,4)),1)
    def test_zero_support(self):
        t=np.arange(50)*.002
        m,v=w.curve(t,np.full((50,4),12.5),np.zeros((50,4)),2)
        self.assertFalse(m.any())
        self.assertTrue(np.isnan(v).all())
    def test_centroid(self):
        y=np.arange(22.)**2
        self.assertEqual(w.observe(y,10,'phase',2),64.)
        self.assertEqual(w.observe(y,10,'avg',2),(36/2+49+64+81+100/2)/4)
    def test_no_wrap(self):
        self.assertEqual(w.observe(np.arange(30.),0,'wide',1),0.)
        self.assertEqual(w.observe(np.arange(30.),1,'phase',2),0.)
    def test_strict(self):
        y=np.arange(40.)
        y[21:]=np.nan
        self.assertEqual(w.observe(y,20,'wide',2),12.)
    def test_history_age(self):
        t=2_000_000*np.arange(51)
        self.assertEqual(w.forecast_age(t,100900000),2)
        with self.assertRaises(ValueError):w.forecast_age(t,100000000)
    def test_no_test_fit(self):
        rows=[(10,c,150,abs(w.OFFSETS-.6)) for c in range(4)]
        with self.assertRaises(ValueError):w.choose('D2',rows)
        self.assertEqual(w.choose('D1',rows)[:2],(.625,1))
    def test_no_support_report(self):
        t=np.arange(200)*.002
        _,z=w.curve(t,np.full((200,4),12.5),np.ones((200,4)),10)
        self.assertEqual(w.curve_entries({},0,z[:,0]),[dict(lag_ms=None,rmse=None)])
