import numpy as np
import unittest
from s2r_initial import asym as m


class Fit(unittest.TestCase):
    def test_sides(self):
        self.assertEqual(m.sides(4.5,.25),[4.75,4.25,4.75,4.25])
    def test_domain(self):
        self.assertTrue(m.domain((4.5,0,.59,0,1.,0)))
        self.assertFalse(m.domain((4.5,3.,.59,0,1.,0)))
        self.assertFalse(m.domain((4.5,0,.59,.21,1.,0)))
        self.assertFalse(m.domain((4.5,0,.59,0,1.,.41)))
    def test_seed(self):
        grid=m.sweep()
        self.assertGreater(len(grid),64)
        self.assertEqual(grid,m.sweep())
        self.assertTrue(all(m.domain(x) for x in grid))
        self.assertEqual(len(set(grid)),len(grid))
    def test_score(self):
        with self.assertRaises(ValueError):m.train_case('D2')
