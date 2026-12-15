import unittest
import numpy as np
from s2r_clock import engine as e
from s2r_clock.timing import MS


class ClockStep(unittest.TestCase):
    def test_launch(self):
        self.assertEqual(e.prepare(8353000,False,'fixed',True),(0,True))
        self.assertEqual(e.prepare(8353000,False,'ten',True),(8353000,True))
        self.assertEqual(e.prepare(8353000,False,'parity',True),(0,False))
        self.assertEqual(e.prepare(8353000,False,'both',True),(8353000,False))
    def test_half(self):
        self.assertEqual(e.slot(1500000),3)
        self.assertEqual(e.slot(9852000),20)
        self.assertEqual(e.slot(19852000),40)
    def test_launch_end(self):
        self.assertEqual(e.launch(-12000,True),0)
        self.assertEqual(e.launch(8350000,False),8)
        self.assertEqual(e.launch(7465000,False),6)
    def test_bounds(self):
        with self.assertRaises(ValueError):e.prepare(8350000,False,'leak',True)
        with self.assertRaises(ValueError):e.slot(-1000000)
