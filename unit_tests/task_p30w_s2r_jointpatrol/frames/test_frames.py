import unittest
import numpy as np
from s2r_jointpatrol import frame_audit as f


class FrameTest(unittest.TestCase):
    def setUp(self):
        self.times=np.array([[0,0,0,0],[0,1,0,0],[100,0,0,0],[100,1,0,0]])
        self.data=np.zeros((4,54,96,3),np.uint8)
        self.data[:,:27]=[116,128,143]
        self.data[:,27:]=[80,92,96]

    def test_full_pair(self):
        self.assertTrue(f.grid(self.times,100))

    def test_orphan_lens(self):
        for bad in [self.times[:-1],np.vstack([self.times,[200,0,0,0]]),self.times[[1,0,2,3]]]:
            with self.assertRaises(ValueError):f.grid(bad,100)

    def test_extra_tick(self):
        with self.assertRaises(ValueError):f.grid(self.times,80)

    def test_pixel_only(self):
        self.data[1,10,20,2]+=1
        np.testing.assert_array_equal(f.nonbackground(self.data),[False,True,False,False])

    def test_invalid_frame(self):
        with self.assertRaises(ValueError):f.nonbackground(self.data[:,:53])

    def test_coverage(self):
        # 0 and 100 ms pairs are visible, 200 ms is too late. Second first seen at terminal tick.
        r=f.delivery(np.array([95,199,286])*10**6, np.arange(0,201,20),
                     np.array([-1]*5+[0]*5+[1]),200)
        self.assertEqual(r,dict(arrived=2,pending=1,terminal_only=1,observed=1))

    def test_early(self):
        with self.assertRaises(ValueError):
            f.delivery(np.array([95,199,286])*10**6, np.arange(0,201,20),
                       np.array([-1]*4+[0]*6+[1]),200)

    def test_skipped_serial(self):
        with self.assertRaises(ValueError):
            f.delivery(np.array([8,9])*10**6,np.array([0,20]),np.array([-1,1]),20)

    def test_label_integrity(self):
        self.times[-1,-1]=-1
        with self.assertRaises(ValueError):f.grid(self.times,100)

    def test_frozen_jobs(self):
        items=f.jobs()
        self.assertEqual(len(items),128)
        self.assertEqual({name for name,item in items},{'新图','面板','旧图'})
