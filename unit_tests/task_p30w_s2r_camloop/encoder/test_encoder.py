import unittest
import numpy as np
from s2r_camloop.encoder import quant, cumulative, valid, shifted, angles, smooth, choose

class TestEncoder(unittest.TestCase):
    def setUp(self):
        self.t=np.array([0,1,3,4,5,6,7],np.int64)*1000000
        self.x=np.arange(7.)[:,None]
    def test_E1_grid(self):
        np.testing.assert_allclose(quant(np.array([.13,.26]),.1,.02),[.12,.22])
    def test_E1_clip(self):
        self.x[2]=12.49
        np.testing.assert_equal(valid(self.x,2).ravel(),[False]*3+[True]*2)
    def test_E2_clock(self):
        np.testing.assert_allclose(cumulative(self.t,self.x)[:3,0],[0,.0005,.0035])
    def test_E2_gap(self):
        with self.assertRaises(ValueError):cumulative(self.t*10,self.x)
    def test_E2_shift(self):
        y=shifted(self.t,self.x,.5)
        self.assertAlmostEqual(y[1,0],1.25)
        self.assertTrue(np.isnan(y[-1,0]))
    def test_E2_rotation(self):
        a=.1
        c,s=np.cos(a),np.sin(a)
        rot=np.array([np.eye(3),[[c,-s,0],[s,c,0],[0,0,1]]])
        np.testing.assert_allclose(angles(rot),[[0,0,0],[0,0,.1]])
    def test_E2_past(self):
        y=smooth(self.x,3)
        self.assertTrue(np.isnan(y[1,0]))
        self.assertEqual(y[3,0],2)
    def test_E3_fit_only(self):
        a={'左横移_003':[1,2],'左横移_005':[1,2]}
        self.assertEqual(choose(a,[0,2]),0)
        with self.assertRaises(ValueError):choose(dict(a,D7=[2,0]),[0,2])
    def test_E3_gyro_row_order(self):
        from s2r_camloop.encoder_run import integrated_pose
        quat=np.zeros((7,4),order='F')
        quat[:,0]=1.
        v=np.zeros((7,3))
        v[:,2]=1.
        got=integrated_pose(self.t,quat,v)
        np.testing.assert_allclose(got[-1],[np.cos(.0035),0,0,np.sin(.0035)],atol=1e-12)
    def test_E4_decimation(self):
        from s2r_camloop.encoder import thin
        y=thin(self.t,self.x,2)
        self.assertAlmostEqual(y[1,0],2/3)
        self.assertEqual(y[-1,0],6)
        z=thin(self.t,self.x,4)
        self.assertEqual(z[-1,0],6)
        np.testing.assert_equal(thin(self.t,self.x,1),self.x)
    def test_E4_invalid(self):
        from s2r_camloop.encoder import thin
        with self.assertRaises(ValueError):thin(self.t,self.x,0)
        with self.assertRaises(ValueError):thin(self.t[::-1],self.x,2)
    def test_E5_slow_rotation(self):
        from s2r_camloop.encoder import implied
        w=np.array([.1,1.,-1.,-.8])
        a=np.array([.1,.0025,-.005,-.006])
        dt=implied(a,w)
        self.assertTrue(np.isnan(dt[0]))
        np.testing.assert_allclose(dt[1:],[2.5,5.,7.5])
