import unittest
from s2r_hipphase.frame_delay import availability
class TestClock(unittest.TestCase):
    def test_no_early(self):
        self.assertEqual(availability(101000001,80000000,1000000,0),(100.000001,120))
    def test_imu_late(self):
        self.assertEqual(availability(1,2,4,3),(0.,0))
    def test_exact(self):self.assertEqual(availability(90000001,100000001,1,1),(100.,100))
    def test_negative(self):
        with self.assertRaises(ValueError):availability(-1,0,1,1)
    def test_nans(self):
        with self.assertRaises(ValueError):availability(2,4,1,float('nan'))
