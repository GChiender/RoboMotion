import unittest
from media_margins import forward, review
class Distance(unittest.TestCase):
    def test_tie(self):
        self.assertEqual(forward([1,5,10],[0,2,9]),{1:0,5:2,10:9})
        self.assertEqual(forward([1,5],[]),{})
    def test_margin(self):
        value=review({1:5,21000000:10},{10000001:5,21000001:5})
        self.assertEqual(value['paired'],2)
        self.assertEqual(value['within10ms'],2)
        self.assertEqual(value['guard10ms'],1)
