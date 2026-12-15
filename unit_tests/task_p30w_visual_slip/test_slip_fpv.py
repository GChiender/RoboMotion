from pathlib import Path
import sys
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'Tools/p30_route_sim'))


class DirectionOverlay(unittest.TestCase):
    def test_physical_optical_axis_follows_yaw_but_travel_comes_from_displacement(self):
        source=ROOT/'Tools/p30_route_sim/slip_fpv.py'
        self.assertTrue(source.exists(),'triple heading first-person view unavailable')
        from slip_fpv import angles_at
        ts=np.array([0.,.05,.10])
        pose=np.array([[0.,0.,0.],[.008,.006,0.],[.008,.006,1.0]])
        body,course,lens=angles_at(ts,pose,.05)
        self.assertAlmostEqual(course,36.869898,places=5)
        self.assertEqual(body,0.)
        self.assertEqual(lens,body)
        body,course,lens=angles_at(ts,pose,.10)
        self.assertIsNone(course)
        self.assertAlmostEqual(lens,57.29578,places=4)
        self.assertIsNone(angles_at(ts,pose,0.)[1])
