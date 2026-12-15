import math,unittest
import numpy as np
from s2r_precision.measure import check_lens,efforts,holds
from s2r_precision.optics import CAL

class Evidence(unittest.TestCase):
    def setUp(self):
        self.body=np.zeros((8,7))
        h=np.deg2rad([179,179,180,-179,-178,-170,-130,-130])
        self.body[:,0]=[0,0,.03,.05,.07,.8,1,1]
        self.body[:,3]=np.cos(h*.5)
        self.body[:,6]=np.sin(h*.5)
        self.t=np.arange(-20,140,20)
        self.z=np.array([0,1,1,1,1,0,1,1])
    def test_binding(self):
        self.assertTrue(check_lens({'mode':'lens','calibration':CAL},CAL))
        self.assertFalse(check_lens({'mode':'lens','calibration':'standard'},CAL))
        self.assertFalse(check_lens({'mode':'drag','calibration':CAL},CAL))
        self.assertFalse(check_lens({'mode':'other','calibration':CAL},CAL))
    def test_kinematics(self):
        items=holds(self.t,self.z,self.body)
        self.assertEqual(len(items),2)
        self.assertEqual((items[0]['start'],items[0]['last'],items[0]['first_over']),(0,60,60))
        self.assertAlmostEqual(items[0]['peak_mm'],70.)
        self.assertAlmostEqual(items[0]['peak_deg'],3.)
        self.assertIsNone(items[1]['first_over'])
    def test_no_zero(self):
        self.assertEqual(holds(self.t,self.z*0,self.body),[])
    def test_bad(self):
        with self.assertRaises(ValueError):holds(self.t*2,self.z,self.body)
        self.body[-1,0]=np.nan
        with self.assertRaises(ValueError):holds(self.t,self.z,self.body)
    def test_check_mit(self):
        v=np.tile([-.2,.25,.1,.125],(22,1))
        v[15,0]=-.3
        y=efforts(v,np.arange(22)>0)
        np.testing.assert_allclose(y[3],[.12,-.15,-.06,-.075])
        np.testing.assert_allclose(y[14],[1.2,-1.2,-.6,-.75])
        self.assertFalse(y[:3].any() or y[15:18].any())
        np.testing.assert_allclose(y[3],y[18])
