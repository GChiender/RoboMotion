import unittest
import numpy as np
from s2r_lookahead.phase_math import origin, gate, MS

class Phase(unittest.TestCase):
    def test_prefix(self):
        # Final packet at or after the start is strictly excluded.
        times=np.arange(4)*2*MS
        q=np.array([12.48,12.5,12.5,4.])
        d=np.array([10.,10.,20.,np.nan])
        a=origin(times,q,d,6*MS)
        self.assertAlmostEqual(a['history'],12.53)
        self.assertEqual(a['anchor_ns'],0)
        self.assertEqual(a['last_ns'],4*MS)
        self.assertEqual(a['edge'],12.5)
    def test_gap_no_unwrap(self):
        a=origin(np.array([1,10,12])*MS,np.array([-12.,-12.5,-12.5]),np.ones(3),13*MS)
        self.assertEqual((a['history'],a['far'],a['anchor_ns']),(-12.5,-25.,None))
    def test_no_clipping(self):
        a=origin(np.array([1,3])*MS,np.array([10.,9.]),np.ones(2),4*MS)
        self.assertEqual((a['history'],a['far'],a['edge']),(9.,9.,9.))
    def test_stale(self):
        with self.assertRaises(ValueError):origin(np.array([0]),np.array([1.]),np.array([1.]),5*MS)
    def test_boundaries(self):
        self.assertTrue(gate([12.49,0.,0.,0.],.2))
        self.assertFalse(gate([-12.499,0.,0.,0.],.19999))
        self.assertFalse(gate([0.,0.,0.,0.],.5))
    def test_crossed(self):
        from s2r_lookahead.phase_audit import crossed
        a=crossed([.3,0,0,0],[0]*4,[0,.4,0,0],[0,.3,0,0])
        self.assertAlmostEqual(a['real_walk_sim_stand'],.3)
        self.assertAlmostEqual(a['sim_walk_real_stand'],.4)
        self.assertAlmostEqual(a['sim'],.1)
    def test_bad_shape(self):
        from s2r_lookahead.phase_audit import crossed
        with self.assertRaises(ValueError):crossed([0]*3,*[[0]*4]*3)
