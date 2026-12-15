import unittest
from s2r_recheck.rgb_delivery import timing,identity

class Delivery(unittest.TestCase):
    def test_complete(self):
        self.assertEqual(timing([50,20],[10,11],6,8,5,20),([50,20],60,65,80))
        self.assertEqual(timing([50,20],[10,11],70,90,5,20),([81,70],91,96,111))
        self.assertEqual(timing([50,20],[10,11],6,90,5,20),([50,20],90,95,110))
    def test_invalid_cost(self):
        for q in [([1],[2],0,0,3,2),([1],[0],0,0,1,3),([1,2],[1],0,0,1,3)]:
            with self.assertRaises(ValueError):timing(*q)
    def test_identity(self):
        r=dict(camera='video0',sequence=12,segment=1,idx=4,sha256='a'*64)
        self.assertTrue(identity(r,r))
        for k in r:self.assertFalse(identity(r,{**r,k:None}))
