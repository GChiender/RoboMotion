import unittest,numpy as np
from s2r_headstart.contrast import prefix
class Prefix(unittest.TestCase):
    def test_only_common(self):
        self.assertEqual(prefix(np.array([[1],[2],[4]]),np.array([[1],[2],[0]]),2),2)
    def test_unexpected_move(self):
        with self.assertRaises(ValueError):prefix(np.array([[1],[3]]),np.array([[1],[2]]),2)
    def test_missing(self):
        with self.assertRaises(ValueError):prefix(np.array([1]),np.array([1]),2)
    def test_nan(self):
        with self.assertRaises(ValueError):prefix(np.array([np.nan]),np.array([np.nan]),1)
