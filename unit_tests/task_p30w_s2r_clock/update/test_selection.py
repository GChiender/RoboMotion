import unittest
from s2r_clock import select_frame as a


class Selection(unittest.TestCase):
    def test_no_matching_action(self):
        self.assertEqual(a.select([0,0,0,0],7),None)
        self.assertEqual(a.select([1,2,2,4],7),None)
    def test_minimum(self):
        self.assertEqual(a.select([2,2,1,0],3),None)
        self.assertEqual(a.select([4,6,1,1],10),1)
    def test_ambiguity(self):
        self.assertIsNone(a.select([6,6,6,1],7))
        self.assertEqual(a.select([1,0,6,0],8),2)
    def test_invalid(self):
        with self.assertRaises(ValueError):a.select([6,0],3)
    def test_outputs(self):
        names=[a.filename('CR2',v) for v in ['constant','uniform','history',None]]
        self.assertEqual(len(set(names)),4)
