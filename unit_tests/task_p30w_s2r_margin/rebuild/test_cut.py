import unittest
import numpy as np
from s2r_margin.rebuild_cut import prefix_ids


class TestCut(unittest.TestCase):
    def test_late_imu(self):
        board=np.arange(30,dtype=np.int64)
        host=board*10
        self.assertEqual(prefix_ids(board,host,25,239).tolist(),list(range(4,24)))

    def test_board_only(self):
        clock=np.arange(26)
        self.assertEqual(prefix_ids(clock,clock,25,24,False).tolist(),list(range(5,25)))

    def test_same_arrival(self):
        clock=np.arange(26)
        self.assertEqual(prefix_ids(clock,clock,25,24,True).tolist(),list(range(4,24)))

    def test_short_prefix(self):
        clock=np.arange(19)
        with self.assertRaises(ValueError):prefix_ids(clock,clock,22,22)

    def test_bad_clock(self):
        clock=np.arange(40)
        with self.assertRaises(ValueError):prefix_ids(clock[::-1],clock,25,25)

    def test_bad_host(self):
        clock=np.arange(40)
        with self.assertRaises(ValueError):prefix_ids(clock,clock[::-1],25,25)

    def test_clock_shape(self):
        clock=np.arange(40)
        with self.assertRaises(ValueError):prefix_ids(clock[:,None],clock[:,None],25,25)

    def test_clock_float(self):
        clock=np.arange(40.)
        with self.assertRaises(ValueError):prefix_ids(clock,clock,25,25)
