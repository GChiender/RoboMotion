import unittest
import numpy as np
from s2r_handoff.optic_math import wrap,blend,available,oriented,accept
class TestVision(unittest.TestCase):
    def test_wrap(self):self.assertAlmostEqual(wrap(359),-1)
    def test_wrap_signed(self):self.assertAlmostEqual(wrap(-185),175)
    def test_interp(self):self.assertAlmostEqual(wrap(blend(359,3,.5)),1)
    def test_reverse(self):self.assertAlmostEqual(wrap(blend(2,358,.25)),1)
    def test_right(self):self.assertEqual(available([100,200],[150,210],210,200),1)
    def test_causal(self):self.assertEqual(available([100,200],[150,210],209,200),-1)
    def test_future(self):self.assertEqual(available([100,200],[150,210],290,201),-1)
    def test_nopad(self):self.assertEqual(available([100,200],[150,210],290,99),-1)
    def test_sign(self):self.assertAlmostEqual(oriented(359,2.,360),1.)
    def test_minimum(self):self.assertTrue(accept(.55,4,-36.))
    def test_insufficient(self):self.assertFalse(accept(.7,3,-20.))
    def test_too_far(self):self.assertFalse(accept(.9,9,37.))
