import unittest
from s2r_contactbias.phase_post import relation

class TestRelation(unittest.TestCase):
    def test_same(self):self.assertEqual(relation(5,1),'same')
    def test_other(self):self.assertEqual(relation(-5,2),'opposite')
    def test_missing(self):self.assertEqual(relation(4.999,75),'unclear')
    def test_zero(self):self.assertEqual(relation(5,0),'unclear')
    def test_limit(self):self.assertEqual(relation(5,50,50),'unclear')
    def test_invalid(self):
        with self.assertRaises(ValueError):relation(float('nan'),1)
