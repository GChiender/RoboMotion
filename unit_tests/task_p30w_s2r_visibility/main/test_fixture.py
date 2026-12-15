import unittest
from s2r_visibility.fixture import config,cross

class Crossing(unittest.TestCase):
    def test_boundaries(self):
        c=config('M301')
        self.assertEqual(c['start'],280)
        for ms in [279,1720,2819,4260]:
            self.assertIsNone(cross(c,(0,0,0),ms))
        self.assertEqual(cross(c,(0,0,0),280),(1.05,-.72))
        self.assertEqual(cross(c,(0,0,0),2820),(1.05,.72))
    def test_hidden(self):
        for name in ('M325','M332'):
            self.assertIsNone(cross(config(name),(0,0,0),680))
        self.assertIsNone(cross(config('M305'),None,380))
    def test_set(self):
        for s in ('M300','M333','P301'):
            with self.assertRaises(ValueError):
                config(s)
