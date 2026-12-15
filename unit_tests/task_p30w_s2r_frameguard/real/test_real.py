import unittest
import numpy as np
import cv2
from s2r_frameguard import real as r


class Guard(unittest.TestCase):
    def test_streak(self):
        np.testing.assert_equal(r.hits([3,4,5,6], [1,1,1]), [0,0,1,1])

    def test_gap(self):
        np.testing.assert_equal(r.hits([0,1,3,4,5], [1,1,1,1]), [0,0,0,0,1])

    def test_repeats(self):
        np.testing.assert_equal(r.hits([0,1,2,3,4], [1,0,1,1]), [0,0,0,0,1])

    def test_independent(self):
        np.testing.assert_equal(r.hits([0,1,2,3], [[1,0],[1,1],[0,1]]), [[0,0],[0,0],[1,0],[0,1]])

    def test_empty(self):
        self.assertEqual(len(r.hits([], [])), 0)

    def test_bad_lengths(self):
        with self.assertRaises(ValueError):
            r.hits([3], [1])

    def test_pixels(self):
        a=np.zeros((720,1280,3),np.uint8)
        b=a.copy()
        b[0,0]=1
        self.assertEqual(r.delta((b'a',a,r.reduce(a)),(b'b',b,r.reduce(b))), (False,False,True,0.0))

    def test_modified_header(self):
        j=cv2.imencode('.jpg',np.zeros((720,1280,3),np.uint8))[1].tobytes()
        self.assertEqual(r.delta(r.decode(j), r.decode(r.comment(j,4))), (False,True,True,0.0))

    def test_gyro(self):
        self.assertEqual(r.motion([0,5,10],[0.04]*3,[0.01]*3,0,10),'quiet')
        self.assertEqual(r.motion([0,5,10],[0.6]*3,[-0.6]*3,0,10),'turn')

    def test_missing(self):
        self.assertEqual(r.motion([0,20000000],[0.0]*2,[0.0]*2,0,20000000),'unknown')
        self.assertEqual(r.motion([2,4],[0.0]*2,[0.0]*2,0,4),'unknown')

class Injection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        src=np.random.default_rng(17).integers(0,255,(720,1280,3),np.uint8)
        jpeg=cv2.imencode('.jpg',src)[1].tobytes()
        cls.metrics=r.simulated(jpeg,4)

    def check_mode(self,mode):
        edges=np.zeros((4,2,4))
        edges[:,0]=self.metrics[mode]
        edges[:,1,3]=5
        hits=r.alarms(np.arange(5),edges)
        self.assertFalse(hits[:,1].any())
        return hits[:,0]

    def test_bytes_not_pixels(self):
        v=self.check_mode('comment')
        np.testing.assert_equal(v[:,0], [0,0,0,0,0])
        np.testing.assert_equal(v[:,1], [0,0,1,1,1])

    def test_single_lane_copy(self):
        v=self.check_mode('copy')
        self.assertTrue(v[2:].all())
        self.assertFalse(v[:2].any())

    def test_fixed_quality(self):
        v=self.check_mode('Q85')
        np.testing.assert_equal(v[:,1], [0,0,0,1,1])

    def test_variable_quality(self):
        self.assertFalse(self.check_mode('Qcycle')[:,:3].any())

    def test_mad_no_rounding(self):
        v=np.zeros((2,2,4))
        v[:,:,3]=[.25,.25001]
        a=r.alarms([7,8,9],v)
        np.testing.assert_equal(a[-1,:,3], [True,False])

    def test_yaw(self):
        self.assertEqual(r.motion([0,1,2],[.3]*3,[-.2,-.2,-.2],0,2),'yaw')
        self.assertEqual(r.motion([0,1,2],[.4]*3,[-.3,.3,-.3],0,2),'other')
        self.assertEqual(r.motion([0,1,2],[np.nan]*3,[.3]*3,0,2),'unknown')

class Reserve(unittest.TestCase):
    def test_reserve(self):
        from s2r_frameguard.real_run import reserve
        first=[('quiet',0),('turn',42),('turn',63)]
        all_donors=[('quiet',0),('turn',21),('turn',42),('turn',63),('turn',84)]
        self.assertEqual(reserve(first,all_donors), [('turn',21),('turn',84)])

    def test_overlap(self):
        from s2r_frameguard.real_run import reserve
        with self.assertRaises(ValueError):
            reserve([('turn',42)],[('turn',41),('turn',42)])
