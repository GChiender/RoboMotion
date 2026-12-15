import unittest
from s2r_initial import matrix


class Matrix(unittest.TestCase):
    def test_layouts(self):
        scenes=matrix.rooms()
        self.assertEqual(60,len(scenes))
        self.assertEqual(len(set(v['family'] for v in scenes)),30)
    def test_wrong_series(self):
        with self.assertRaises(ValueError):matrix.validate(['P%02d'%i for i in range(1,61)])
    def test_duplicate(self):
        with self.assertRaises(ValueError):matrix.validate(['P01']*60)
