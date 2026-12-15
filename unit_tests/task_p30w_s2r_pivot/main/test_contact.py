import unittest
from s2r_pivot import contact as c
class Choice(unittest.TestCase):
    def test_relative(self):
        self.assertEqual(c.choose([[10.,1.],[5.,1.1],[1.,3.]]),1)
    def test_reject(self):
        for data in ([[0.,1.],[1.,0.]],[[1.],[float('inf')]],[],[[1.],[-1.]]):
            with self.assertRaises(ValueError):c.choose(data)
    def test_tie(self):
        self.assertEqual(c.choose([[1.],[1.]]),0)
