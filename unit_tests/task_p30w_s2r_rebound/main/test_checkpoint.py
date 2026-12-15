import unittest
import numpy as np
from s2r_rebound.checkpoint import locate
class Order(unittest.TestCase):
    def setUp(self):
        self.c=np.zeros((6,8));self.c[:,0]=np.arange(6)*20-3200
        self.c[:4,2]=[.08,.06,.04,.02]
    def test_after_ramp(self):self.assertEqual(locate(self.c,-3180),4)
    def test_yaw_last(self):
        self.c[4,4]=.03
        self.assertEqual(locate(self.c,-3180),5)
    def test_no_new_zero(self):
        with self.assertRaises(ValueError):locate(self.c,-3100)
    def test_clock_gap(self):
        self.c[2,0]+=20
        with self.assertRaises(ValueError):locate(self.c,-3180)
    def test_not_on_grid(self):
        with self.assertRaises(ValueError):locate(self.c,-3179)
    def test_invalid(self):
        self.c[2,2]=np.nan
        with self.assertRaises(ValueError):locate(self.c,-3180)
    def test_premature_end(self):
        with self.assertRaises(ValueError):locate(self.c[:4],-3180)
