import unittest
from s2r_impact.rotation import split
class Attribution(unittest.TestCase):
    def test_heading(self):
        self.assertEqual(split(10,10,4,4),(0.,-6.))
    def test_symmetric(self):
        self.assertEqual(split(10,11,7,6),(0.,-4.))
    def test_reversed(self):
        f=split(2,5,8,4)
        b=split(4,8,5,2)
        self.assertEqual(f,tuple(-x for x in b))
        self.assertEqual(sum(f),2.)
    def test_invalid(self):
        with self.assertRaises(ValueError):split(1,2,float('nan'),1)
