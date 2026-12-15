import unittest
import numpy as np
from s2r_scenecam import intrinsic_math as im

class Projection(unittest.TestCase):
    def test_screen_center_and_sign(self):
        z=np.array([[0.,0.,1.],[.1,-.1,1.]])
        out=im.project(z,400.,0.)
        self.assertIsNotNone(out)
        np.testing.assert_allclose(out,[[319.5,179.5],[359.5,139.5]])

    def test_roundtrip(self):
        u=np.array([[-.5,-.5],[639.5,359.5],[122.3,311.7],[319.5,179.5]])
        for k in [0.,.11,-.05]:
            p=im.bearings(u,391.,k)
            self.assertIsNotNone(p)
            np.testing.assert_allclose(im.project(p,391.,k),u,atol=1e-10)

    def test_outside(self):
        pts=im.project(np.array([[2.,0.,1.],[0.,1.,-1.],[0.,1.,0.]]),390.,.11)
        self.assertIsNotNone(pts)
        self.assertTrue(np.isnan(pts).all())
        with self.assertRaises(ValueError):im.project(np.zeros((2,2)),390.,0.)

    def test_fov(self):
        self.assertAlmostEqual(im.fov(320.,0.,320),90.)
        self.assertAlmostEqual(im.fov(320./np.tan(np.radians(59)),0.,320),118.)
        self.assertLess(im.fov(391.,.11,320),im.fov(391.,0.,320))

    def test_yaw(self):
        # A left turn moves a fixed object to the right in either camera.
        for cam in ('video0','video2'):
            u=np.array([[319.5,179.5]])
            a=np.array([[0,0,np.pi/6]])
            result=im.predict(u,a,cam,390.,0.,np.zeros(3))
            self.assertIsNotNone(result)
            np.testing.assert_allclose(result[0],[319.5+390/np.sqrt(3),179.5],atol=1e-9)

class Clocks(unittest.TestCase):
    def test_skew(self):
        rear=np.array([[0,1,3],[10,111,311]]) 
        front=np.array([[0,1,2],[6,109,211]])
        got=im.skew(rear,front)
        self.assertIsNotNone(got)
        ids,gaps=got
        np.testing.assert_array_equal(ids,[0,1])
        np.testing.assert_array_equal(gaps,[4,2])
        np.testing.assert_array_equal(im.skew(front,rear)[1],[-4,-2])

    def test_invalid(self):
        good=np.array([[0,1],[10,111]])
        for bad in [np.array([[1,1],[2,3]]),np.array([[1,2],[5,4]]),np.array([[9,10],[1,2]])]:
            with self.assertRaises(ValueError):im.skew(good,bad)

    def test_scaled_frame(self):
        self.assertAlmostEqual(im.fov(390*.15,.11,48),im.fov(390,.11,320))
        with self.assertRaises(ValueError):im.fov(100,.11,320)

from s2r_scenecam import intrinsic_time as it

class Timing(unittest.TestCase):
    def test_fixed_phase(self):
        a=it.rotation(np.array([5.,-4.,-8.]),np.zeros(3),lambda x,y:(y-x)[:,None]*np.array([0.,0.,.001]),-4.)
        self.assertIsNotNone(a)
        np.testing.assert_allclose(a[:,2],[.009,0.,-.004])

    def test_each_clock(self):
        self.assertEqual(it.matched({1:7.,2:9.},{0:-2.,1:2.}),[(1,7.,2.)])

    def test_invalid_gyro(self):
        with self.assertRaises(ValueError):
            it.rotation(np.array([1.,np.nan]),np.zeros(2),lambda x,y:np.zeros((2,3)),0.)

class LensChecks(unittest.TestCase):
    def test_projection_does_not_clip(self):
        x=im.project(np.array([[.9,0.,1.]]),390.,0.)
        self.assertGreater(x[0,0],639.5)

    def test_effective_width(self):
        from s2r_scenecam.intrinsic_run import modes
        p=modes(np.array([392.,.11,0.,0.,0.]))
        def width(x):return im.fov(*x[:2],320.)
        self.assertAlmostEqual(width(p['edge']),width(p['radial']))
        self.assertLess(width(p['radial']),width(p['focal']))
        self.assertLess(width(p['focal']),width(p['legacy']))

    def test_metadata_not_a_unique_front_rear_mapping(self):
        from s2r_scenecam.intrinsic_source import header,clock
        configured={x['configured_usb'] for x in header()}
        for line in clock():
            self.assertTrue(configured.isdisjoint({line['video0_usb'],line['video2_usb']}))
