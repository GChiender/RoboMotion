from unittest import TestCase
import numpy as np
from s2r_handoff.measure import settled


class Measures(TestCase):
    def setUp(self):
        self.v=np.full(26,.01)
        self.w=np.full(26,.05)

    def test_half_second(self):
        self.assertEqual(np.flatnonzero(settled(self.v,self.w)).tolist(),[24,25])

    def test_bad_spin(self):
        self.w[0]=.0500001
        self.assertEqual(np.flatnonzero(settled(self.v,self.w)).tolist(),[25])

    def test_fast(self):
        self.v[-2]=.0100001
        self.assertFalse(settled(self.v,self.w).any())

    def test_missing(self):
        self.w[0]=np.nan
        with self.assertRaises(ValueError):settled(self.v,self.w)

    def test_short(self):
        self.assertFalse(settled(self.v[:24],self.w[:24]).any())
