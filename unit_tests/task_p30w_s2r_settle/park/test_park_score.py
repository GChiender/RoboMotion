import unittest
import numpy as np
from s2r_settle import park_score as score

class TestParkScore(unittest.TestCase):
    def test_revoke_is_immediate_and_recovery_needs_new_window(self):
        s=np.zeros((58,13))
        s[:,7]=.01
        s[:,12]=.05
        s[30,7]=.010001
        s[56,12]=-.05001
        status=score.stop25(s)
        self.assertEqual([24,25,26,27,28,29,55],np.flatnonzero(status).tolist())
        self.assertEqual(score.breaks(status),[(30,55),(56,58)])

    def test_yaw_unwrap(self):
        s=np.zeros((2,13))
        a=np.deg2rad([179,-179])*.5
        s[:,3],s[:,6]=np.cos(a),np.sin(a)
        self.assertAlmostEqual(score.angles(s)[1]-score.angles(s)[0],2.)

    def test_only_after_qualification(self):
        self.assertEqual(score.breaks(np.array([False,True,False,False,True])),[(2,4)])
        self.assertEqual(score.breaks(np.array([False,False])),[])
        self.assertEqual(score.breaks(np.array([True,True])),[])

    def test_repeat_assignment(self):
        frame=np.array([[1,1,0,0,0,1,1,1,1,1]])
        self.assertTrue(score.review(frame).all())
        frame[0,2]=1
        self.assertFalse(score.review(frame).all())
