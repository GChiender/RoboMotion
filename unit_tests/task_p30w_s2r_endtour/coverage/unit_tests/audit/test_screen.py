import unittest
from screen import bounded
class Screen(unittest.TestCase):
    def test_null(self):
        self.assertEqual(bounded(None,None,None,None,None,None,None,None),'unpaired')
    def test_bounds(self):
        self.assertEqual(bounded(5,8,4,8,0,-3,4,'True'),'inside')
        self.assertEqual(bounded(5,8,3,8,0,-3,5,'False'),'outside')
        with self.assertRaises(ValueError):bounded(5,8,3,8,0,-3,5,'True')
        with self.assertRaises(ValueError):bounded(5,8,4,8,0,1,4,'False')
