import unittest
from s2r_unified.long import Candidate

def feed(x,j=0,gap=0):
    e=Candidate()
    for i,val in enumerate(x):
        h=[i,i]
        h[j]=val
        e.put(i+6+(gap and i>=gap),i*100,0,0,0,h,True)
    return e

class LongTests(unittest.TestCase):
    def test_four(self):self.assertEqual(feed('abcdabc').alarm,1)
    def test_seven(self):self.assertEqual(feed('abcdefgabc',1).alarm,2)
    def test_eight(self):self.assertEqual(feed('abcdefghabc',1).alarm,2)
    def test_blind(self):self.assertFalse(feed('abcdefghiabc').alarm)
    def test_two(self):self.assertFalse(feed('abcdefgab',1).alarm)
    def test_gap(self):self.assertFalse(feed('abcdefgabc',1,4).alarm)
    def test_prior_three(self):self.assertEqual(feed('abcabc').alarm,1)
    def test_hold(self):self.assertEqual(feed('abcdefgabc123456789',1).alarm,2)
