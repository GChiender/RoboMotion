import unittest
from s2r_headstart.span import cover
class TestSpan(unittest.TestCase):
    def test_empty(self):
        self.assertEqual(cover([],{},10),(0,0,'',None))
    def test_equal(self):
        self.assertEqual(cover(['X'],{'X':10},10),(10,0,'X',10))
    def test_first_cut(self):
        self.assertEqual(cover(['X','Y','Z'],dict(X=4,Y=7,Z=1),10),(12,1,'Y',6))
    def test_fully_covered(self):
        self.assertEqual(cover(['Y','X'],dict(Y=1,X=2),4),(3,2,'',None))
    def test_duplicates(self):
        with self.assertRaises(ValueError):cover(['Y','Y'],dict(Y=1),4)
    def test_bad_clock(self):
        for n in [0,True,2.8,-1]:
            with self.assertRaises(ValueError):cover(['Y'],dict(Y=1),n)
    def test_invalid_later_jobs(self):
        for m in [{},dict(Y=-10),dict(Y=True),dict(Y=2.5)]:
            with self.assertRaises(ValueError):cover(['X','Y'],dict(X=20,**m),5)
