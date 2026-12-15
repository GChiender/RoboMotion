import unittest,numpy as np
from s2r_scenecam.rating import stop_index
class Stops(unittest.TestCase):
    def test_continuous_quiet_window(self):
        t=np.arange(20)*20
        a=np.array([True]*3+[False]+[True]*2+[False]*14)
        self.assertEqual(stop_index(t,a,50),6)
        self.assertEqual(stop_index(t,a,140),7)
        self.assertIsNone(stop_index(t,a,420))
    def test_insufficient_settling(self):
        self.assertIsNone(stop_index(np.arange(20)*20,np.zeros(20,bool),220))
