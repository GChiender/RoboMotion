import math,unittest
import numpy as np
from s2r_clock import hold_age as a
from s2r_clock.hold_replay import pose

class Sensitivity(unittest.TestCase):
    def test_extrinsic(self):
        q=np.array([1.,2.,.6,1.,0.,0.,0.])
        r=a.rotate(q,1.)
        self.assertAlmostEqual(math.degrees(pose(r)[2]),1.)
        self.assertAlmostEqual(np.linalg.norm(r[3:]),1.)
        self.assertEqual(q[6],0.)
        self.assertTrue(np.allclose(a.rotate(r,-1.),q))
    def test_denominators(self):
        x=a.rates([(True,True),(False,False),(True,False),(False,True)])
        self.assertEqual([x[k] for k in ('valid','invalid','true_accept','false_accept','false_reject')],[2,2,1,1,1])
        self.assertEqual(a.rates([(True,True)])['fa_rate'],None)
