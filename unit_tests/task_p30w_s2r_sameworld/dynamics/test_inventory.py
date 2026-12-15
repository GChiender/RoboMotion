import unittest
from s2r_sameworld.dynamics_grade import unique

class Inventory(unittest.TestCase):
    def setUp(self):
        self.rows=[dict(k=k,i=i) for k in ('C','D') for i in range(2)]
        self.expected={(k,i) for k in ('C','D') for i in range(2)}
    def test_permutation(self):
        self.assertEqual(set(unique(self.rows[::-1],('k','i'),self.expected)),self.expected)
    def test_duplicate(self):
        with self.assertRaises(ValueError):unique(self.rows+self.rows[:1],('k','i'),self.expected)
    def test_omission(self):
        with self.assertRaises(ValueError):unique(self.rows[1:],('k','i'),self.expected)
    def test_incorrect_key(self):
        self.rows[0]['k']='X'
        with self.assertRaises(ValueError):unique(self.rows,('k','i'),self.expected)
