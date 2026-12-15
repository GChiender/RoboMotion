import unittest
from s2r_initial import bounded as b

class TestFit(unittest.TestCase):
    def test_restrict(self):
        self.assertTrue(b.allowed([4.5,1,.59,0,1.,-.2]))
        self.assertFalse(b.allowed([4.6,1,.59,0,1.,-.2]))
        self.assertFalse(b.allowed([4.5,0,.5,.03,1.,0]))
    def test_develop(self):
        with self.assertRaises(ValueError):b.admit(['D1','CL2','CR1','CR2'])
    def test_partial_degradation(self):
        self.assertFalse(b.accept([.8,1.02,.80]))
        self.assertTrue(b.accept([.8,.98,.96]))
