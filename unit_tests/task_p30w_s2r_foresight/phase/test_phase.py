import unittest
import numpy as np
from s2r_foresight.phase_math import schedule, estimate

class Origin(unittest.TestCase):
    def test_cap(self):
        w=np.ones(1001,dtype=bool)
        left=np.tile([0.,0.,1.],(len(w),1))
        right=-left
        self.assertEqual(schedule(w,right,'cap').sum(),501)
        self.assertLess(schedule(w,left,'cap').sum(),501)
        self.assertGreater(schedule(w,left,'negative').sum(),501)
        left[:,2]=.949
        self.assertEqual(schedule(w,left,'cap').sum(),501)

    def test_switch(self):
        cmd=np.zeros((42,3))
        cmd[3:9,2]=1.
        cmd[12:18,2]=1.
        cmd[21:28,2]=-1.
        cmd[32:34,2]=1.
        w=cmd[:,2]!=0.
        for arm,ref in [('rev10',[2,2,1]),('rev30',[2,2,3]),('cap_all30',[3,3,3])]:
            fires=schedule(w,cmd,arm)
            for start,gap in zip((3,12,21),ref):
                self.assertTrue(fires[start])
                self.assertEqual(np.flatnonzero(fires[start:])[1],gap)
            self.assertTrue(fires[32] and fires[34])
            for j in [13,21,24,33]:
                np.testing.assert_array_equal(schedule(w[:j],cmd[:j],arm),fires[:j])

    def test_invalid(self):
        walk=np.ones(4,bool)
        cmd=np.ones((4,3))
        with self.assertRaises(ValueError):
            schedule(walk,cmd,'magic')
        cmd[0,2]=np.nan
        with self.assertRaises(ValueError):
            schedule(walk,cmd,'rev30')

    def test_phase(self):
        t=np.arange(50)/50
        signal=3+.02*np.cos(4*np.pi*t+.25*np.pi)
        angle,amp,share=estimate(signal,.01)
        self.assertAlmostEqual(angle,.125)
        self.assertAlmostEqual(amp,.02)
        self.assertAlmostEqual(share,1.)
        self.assertIsNone(estimate(signal,.05)[0])
        self.assertIsNone(estimate(signal+np.sin(8*np.pi*t),.01)[0])
        self.assertIsNone(estimate(np.ones(50),.01)[0])
        with self.assertRaises(ValueError):
            estimate(signal[1:],.01)
