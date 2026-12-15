import unittest
import numpy as np
from s2r_lighting import approach_math as am


class Approach(unittest.TestCase):
    def test_absolute_vs_relative(self):
        self.assertIsNotNone(am.margin(70, 10, 4.5, .5, False))
        self.assertEqual(am.margin(70, 10, 4.5, .5, False)['failed'], 'none')
        self.assertEqual(am.margin(47, 4, 4.5, .5, True)['failed'], 'distance')
        self.assertEqual(am.margin(47, 4, 4.7, .4, False)['failed'], 'angle')
        with self.assertRaises(ValueError):
            am.margin(50, 2, 4.5, float('nan'), False)

    def test_multiple_holds_and_task_switch(self):
        x = np.zeros((9, 3))
        x[[0, 4, 7], 2] = .04
        self.assertEqual(am.zero_windows(x, np.array([35, 36, 36, 36, 36, 36, 36, 36, 37]), 37),
                         [(1, 4), (5, 7)])

    def test_motion_bound(self):
        o = np.zeros((41, 20))
        o[:, 0] = np.arange(len(o))*20
        o[:, 2] = np.arange(len(o))*.0001
        g = np.zeros((41, 5))
        g[:, 0] = o[:, 0]
        g[:, 1] = o[:, 0]-5
        g[5, 3] = .06
        z = am.estimate(o, g, 30)
        self.assertIsNotNone(z)
        self.assertAlmostEqual(z['observed_mm_s'], 5+np.sqrt(2)*.1)
        self.assertFalse(z['speed_ok'])
        self.assertTrue(am.estimate(o, g, 31)['speed_ok'])
        g[30, 1] += 1
        with self.assertRaises(ValueError):
            am.estimate(o, g, 30)

    def test_prefix_shares_only_matching_samples(self):
        a = np.zeros((4, 3))
        b = a.copy()
        b[2, 1] = 1.e-9
        self.assertEqual(am.prefix(a, b), 2)
        self.assertEqual(am.prefix(a, a), 4)
        self.assertEqual(am.prefix(a, a[:3]), 3)

    def test_speed_window_is_not_standing_permission(self):
        rows = [dict(t_ms=k*20, from_zero_ms=k*20, visible_stop=int(k==2),
                     physical_peak_mm_s=x, physical_peak_spin=.03, speed_ok=int(k>0))
                for k, x in enumerate([11., 10.1, 9.9])]
        out = am.pause(rows)
        self.assertIsNotNone(out)
        self.assertEqual([out['first_est_ms'], out['first_physics_ms'], out['first_stop_ms']], [20, 40, 40])
        with self.assertRaises(ValueError):
            am.pause(rows[::-1])
