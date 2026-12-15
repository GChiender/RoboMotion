import unittest
import numpy as np
from s2r_lighting import settle_math as s


class Static(unittest.TestCase):
    def test_thresholds_and_exclusive_restart(self):
        speed=np.zeros(20)+.01;spin=np.zeros(20)+.05
        speed[0]=.011;speed[11]=.01001;spin[13]=.051;speed[16]=.5
        self.assertEqual(s.window(speed,spin,0,16),(1,[11],[13]))
        self.assertEqual(s.window(speed,spin,0,11),(1,[],[]))
        with self.assertRaises(ValueError):s.window(speed,spin,0,10)
        with self.assertRaises(ValueError):s.window(speed,spin,0,21)

    def test_position_is_boundary_not_after_command(self):
        states=np.zeros((8,2))
        states[2:6]=[[.002,0.],[.002,.003],[.002,0.],[1.,1.]]
        row=s.path(states[1:5])
        self.assertAlmostEqual(row['net_mm'],2)
        self.assertAlmostEqual(row['distance_mm'],8)
        self.assertAlmostEqual(row['excursion_mm'],np.sqrt(13))
        with self.assertRaises(ValueError):s.path(np.array([[0.,0.],[1.,np.nan]]))

    def test_first_and_final_sample(self):
        v=np.array([True,False,True,True,False,True])
        self.assertEqual(s.intervals(v),[(0,1),(2,4),(5,6)])
        with self.assertRaises(ValueError):s.intervals(np.ones(10))


class Simulation(unittest.TestCase):
    def test_observation_from_first_confirmed_bin(self):
        x=np.zeros((81,13))
        x[10:12,7]=.011
        x[41,8]=.012
        x[79,10]=.051
        x[0,8]=.020
        metrics=s.sampled(x)
        self.assertEqual(metrics['xy_active_bins'],2)
        self.assertEqual(metrics['spin_active_bins'],1)
        self.assertEqual(metrics['xy_active_ms'],1.5)
        self.assertEqual(metrics['peak_mm_s'],12.)
        with self.assertRaises(ValueError):s.sampled(x[:-1])

    def test_targets_copy_only_position(self):
        src=np.arange(96,dtype=float).reshape(16,6)
        copy=src.copy()
        fixed=s.targets('fixed',src,np.zeros(12))
        np.testing.assert_array_equal(src,copy)
        np.testing.assert_array_equal(fixed[:12,0],np.zeros(12))
        np.testing.assert_array_equal(fixed[:,1:],copy[:,1:])
        np.testing.assert_array_equal(fixed[12:],copy[12:])
        with self.assertRaises(ValueError):s.targets('other',src,np.zeros(12))
