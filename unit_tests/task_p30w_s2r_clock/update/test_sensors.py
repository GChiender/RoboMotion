import unittest
import numpy as np
from s2r_clock import sense as s


class Sense(unittest.TestCase):
    def test_guard(self):
        t=np.arange(16)*500000
        self.assertEqual(list(s.last(t,np.array([4000000,5250000]),500)),[6,9])
        self.assertEqual(list(s.last(t,np.array([4000000,5250000]),0)),[7,10])
    def test_early(self):
        with self.assertRaises(ValueError):s.last(np.array([0,1,2]),np.array([1]),500)
    def test_causality(self):
        t=np.arange(16)*500000
        with self.assertRaises(ValueError):s.last(t,np.array([4000000]),-1)
    def test_training(self):
        with self.assertRaises(ValueError):s.select({'D1':{},'D2':{}})
    def test_rank_plateau(self):
        vals={n:{g:float(200<=g<=900)*.95 for g in s.GRID} for n in s.p.TRAIN}
        self.assertEqual(s.select(vals)['choice'],550)
