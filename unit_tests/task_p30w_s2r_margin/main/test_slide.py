import unittest
import numpy as np
from s2r_margin.slide import settled
class Window(unittest.TestCase):
    def test_complete(self):
        self.assertEqual(settled(np.full(25,.01),np.full(25,.05),0),25)
        self.assertIsNone(settled(np.zeros(24),np.zeros(24),0))
        self.assertIsNone(settled(np.zeros(30),np.zeros(30),6))
    def test_renewal(self):
        speed=np.zeros(70);spin=np.zeros(70);speed[40]=.0101;spin[2]=.06
        self.assertEqual(settled(speed,spin,3),66)
        spin[-23]=.051
        self.assertIsNone(settled(speed,spin,3))
    def test_invalid(self):
        with self.assertRaises(ValueError):settled(np.full(45,np.nan),np.zeros(45),0)
