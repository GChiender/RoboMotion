import unittest
from s2r_linkbudget.speed import regions

class Lens(unittest.TestCase):
    def test_mixed(self):
        items=[(0,'a'),(1,'b'),(2,'c')]
        self.assertEqual(regions([0,0,1],items,[1,2,3]),[[dict(seat='a',objects=1),dict(seat='b',objects=2)],[dict(seat='c',objects=3)]])
    def test_empty(self):
        self.assertEqual(regions([],[],[]),[[],[]])
    def test_short(self):
        with self.assertRaises(ValueError):regions([0],[(0,'a')],[])
    def test_owner(self):
        for v in (-1,True,2):
            with self.assertRaises(ValueError):regions([v],[(1,'a')],[4])
