import unittest
from s2r_driveclock.causal import order

class Delivery(unittest.TestCase):
    def test_arrival(self):
        self.assertEqual(order(101,201,2,2.499899),(2499900,'early'))
    def test_equality(self):
        self.assertEqual(order(0,500000,0,.0),(0,'equal'))
    def test_after(self):
        self.assertEqual(order(501,600000,5.5,6.),(5900501,'after'))
    def test_missing(self):
        self.assertEqual(order(501,600000,5.5,None),(5900501,'missing'))
    def test_rejected(self):
        with self.assertRaises(ValueError):order(501,500,5.5,.1)
        with self.assertRaises(ValueError):order(501,1000,5.2,.1)
