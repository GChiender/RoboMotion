import unittest
import numpy as np
from s2r_obstruction.motion import MS, STEP, plan

class Bounds(unittest.TestCase):
    def setUp(self):
        self.i = np.arange(20, 116, 5, dtype=np.int64)*MS
        self.j = np.arange(11, 120, 2, dtype=np.int64)*MS
        self.k = self.j.copy()
        self.at = 100*MS

    def test_four_starts_use_only_arrived_samples(self):
        self.assertEqual(plan(self.i, self.j, self.k, self.at), [
            (12,34,40), (8,24,80), (4,14,120), (0,4,160)])
        self.assertEqual(plan(self.i[:17], self.j[:45], self.k[:45], self.at),
                         plan(self.i,self.j,self.k,self.at))

    def test_substep_floor(self):
        self.i[12] += 1
        self.assertEqual(plan(self.i,self.j,self.k,self.at)[:1],[(12,34,39)])
        self.i[12] += STEP-1
        self.assertEqual(plan(self.i,self.j,self.k,self.at)[:1],[(12,34,39)])

    def test_missing_stale_or_reversed(self):
        for bad in [self.at+1, 95*MS, self.at/1.0]:
            with self.assertRaises(ValueError):plan(self.i,self.j,self.k,bad)
        for t in [self.i,self.j,self.k]:
            old = t[3]
            t[3] = t[2]
            with self.assertRaises(ValueError):plan(self.i,self.j,self.k,self.at)
            t[3] = old
        for j,k in [(self.j[:40],self.k),(self.j,self.k[:40]),(self.j,self.k[4:])]:
            with self.assertRaises(ValueError):plan(self.i,j,k,self.at)

    def test_gap(self):
        for idx in range(3):
            args = [self.i,self.j,self.k]
            args[idx] = np.delete(args[idx],[8,9])
            with self.assertRaises(ValueError):plan(*args,self.at)
