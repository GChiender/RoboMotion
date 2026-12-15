import unittest,numpy as np
from s2r_clock.edge import MS
from s2r_clock.edge_grid import follow

class Grid(unittest.TestCase):
    def test_phase_shift(self):
        v=np.arange(25,dtype=np.int64)*20*MS+1797070505123456789
        v[10:]-=MS
        d=follow(v)
        self.assertEqual(d['first_outside_half'],15)
        self.assertEqual(d['step_outside_half'],1)
    def test_missing_cycle(self):
        v=np.arange(25,dtype=np.int64)*20*MS
        v[10:]+=20*MS
        self.assertEqual(follow(v)['first_max_ms'],20.)
    def test_short(self):
        with self.assertRaises(ValueError):follow(np.array([45],np.int64))
