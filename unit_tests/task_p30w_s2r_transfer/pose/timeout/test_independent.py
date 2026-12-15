import unittest

import numpy as np
from independent import deadline, braking


class Independent(unittest.TestCase):
    def test_arrival_precedence(self):
        self.assertIsNone(deadline([60000,180000],120000,290000))
        self.assertEqual(deadline([60000,180200],120000,290000),180000)
        self.assertEqual(deadline([60000,300000],60000,310000),120000)

    def test_braking(self):
        # First decision at 600 ms sees state 29, not 30. Still moving on this tick.
        p=np.zeros((57,45))
        p[:30,7]=.04
        p[30:,0]=.001
        u=np.zeros((57,3))
        u[28:31,0]=[.02,.04,.02]
        r=braking(p,u,np.zeros_like(u),600)
        self.assertAlmostEqual(r['v0_mps'],.04)
        self.assertAlmostEqual(r['peak_decel_mps2'],2.)
        self.assertEqual(r['zero_ms'],20)
        self.assertEqual(r['stable_ms'],500)
        self.assertAlmostEqual(r['max_offset_mm'],1.)

    def test_no_new_target(self):
        p=np.zeros((57,45))
        u=np.zeros((57,3))
        v=u.copy()
        v[30,0]=.01
        with self.assertRaises(ValueError):
            braking(p,u,v,600)

    def test_unstable_end(self):
        p=np.zeros((57,45))
        p[-25,12]=.051
        u=np.zeros((57,3))
        with self.assertRaises(ValueError):
            braking(p,u,u,600)

    def test_already_stable(self):
        p=np.zeros((57,45))
        u=np.zeros((57,3))
        r=braking(p,u,u,600)
        self.assertEqual(r['zero_ms'],0)
        self.assertEqual(r['stable_ms'],0)

    def test_no_bypass(self):
        p=np.zeros((57,45))
        u=np.zeros((57,3))
        u[29,2]=.19
        with self.assertRaises(AssertionError):
            braking(p,u,np.zeros_like(u),600)
