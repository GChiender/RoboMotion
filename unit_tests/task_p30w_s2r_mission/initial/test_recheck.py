import unittest
import numpy as np
from s2r_mission import recheck_local as audit


class Local(unittest.TestCase):
    def test_yaw_and_tail(self):
        x = np.zeros((155,20))
        x[:,3] = 1.
        x[-25,0] = .081
        x[-26,0] = 1.
        r = audit.labels(x,[0.,0.],np.radians(6),0)
        self.assertAlmostEqual(r['yaw'],6)
        self.assertAlmostEqual(r['dist_mm'],81)
        self.assertEqual(r['outside'],1)

    def test_failure_and_cost(self):
        x = np.zeros((155,20))
        x[:,3] = 1.
        x[0,19]=61
        r = audit.labels(x,[0.,0.],0.,4)
        self.assertEqual(r['invalid'],1)
        self.assertAlmostEqual(r['cost'],15.15)

    def test_nominal(self):
        x = np.zeros((155,20))
        x[:,3] = 1.
        row = audit.labels(x,[0.,0.],0.,0)
        self.assertEqual(row['cost'],0.)
