import unittest
from s2r_obstruction.motion import representative,PHASES

class Median(unittest.TestCase):
    def test_signed_yaw(self):
        self.assertEqual(representative(list(zip(PHASES,(2.,-10.,-3.,-1.,9.)))),'warm60')

    def test_stable_tie(self):
        self.assertEqual(representative(list(zip(PHASES,(1.,2.,3.,4.,2.)))),'warm20')

    def test_errors(self):
        p=list(zip(PHASES,range(5)))
        for bad in (p[:4],p[:4]+p[:1],p[:4]+[('warm80',float('nan'))]):
            with self.assertRaises(ValueError):representative(bad)
