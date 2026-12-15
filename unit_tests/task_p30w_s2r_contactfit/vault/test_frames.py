from s2r_contactfit import vault_packets as vp
import unittest
class VisualClock(unittest.TestCase):
    def test_equal(self):self.assertTrue(vp.causal_frame(2,5,2,5))
    def test_future_board(self):self.assertFalse(vp.causal_frame(2,5,3,4))
    def test_future_host(self):self.assertFalse(vp.causal_frame(2,5,1,6))
    def test_past(self):self.assertTrue(vp.causal_frame(2,5,1,4))
