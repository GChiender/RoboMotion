import unittest
from s2r_impact import view


class Viewer(unittest.TestCase):
    def setUp(self):
        self.row = dict(start_ms=100, overlap_ms=0.5, coarse_ms=0, entry_ms=119.5, deny_ms=120,
                        delay_ms=.5, gap_mm=-.01, closest_ms=123.5, clean=0)
        self.ticks = [[100 + i*20, int(i==1), int(i==0), .5 if i==0 else 0,
                       .05 if i==1 else None, .2, .1, .12] for i in range(260)]

    def test_v1_half_ms(self):
        self.assertEqual(view.validate(self.row, self.ticks), 260)

    def test_v2_short(self):
        with self.assertRaises(ValueError):
            view.validate(self.row, self.ticks[:-1])

    def test_v2_skip(self):
        self.ticks[24][0] += 20
        with self.assertRaises(ValueError):
            view.validate(self.row, self.ticks)

    def test_v2_ineligible(self):
        self.ticks[0][2] = 0
        with self.assertRaises(ValueError):
            view.validate(self.row, self.ticks)

    def test_v2_integer_clock(self):
        self.row['overlap_ms'] = 0
        with self.assertRaises(ValueError):
            view.validate(self.row, self.ticks)

    def test_v2_nonfinite(self):
        self.ticks[0][-1] = float('inf')
        with self.assertRaises(ValueError):
            view.validate(self.row, self.ticks)

    def test_v2_conflict(self):
        self.row['clean'] = 1
        with self.assertRaises(ValueError):
            view.validate(self.row, self.ticks)
