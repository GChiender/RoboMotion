import unittest
from s2r_driveclock.calibrate import pick,FIT,GRID
from s2r_driveclock.metrics import stats

class Fit(unittest.TestCase):
    def setUp(self):
        self.x=[dict(clip=k,lag=d,cost=abs(d-2.) if k==FIT[0] else abs(d-4.),events=50) for k in FIT for d in GRID]
    def test_tie(self):self.assertEqual(pick(self.x),2)
    def test_duplicate(self):
        with self.assertRaises(ValueError):pick(self.x+[self.x[0]])
    def test_missing(self):
        with self.assertRaises(ValueError):pick(self.x[1:])
    def test_leak(self):
        with self.assertRaises(ValueError):pick(self.x+[dict(self.x[0],clip='D')])
    def test_unequal(self):
        self.x[0]['events']=47
        with self.assertRaises(ValueError):pick(self.x)
    def test_no_hit(self):
        row=stats([])
        self.assertEqual(row['paired'],0)
        self.assertIsNone(row['delay_mae_ms'])
