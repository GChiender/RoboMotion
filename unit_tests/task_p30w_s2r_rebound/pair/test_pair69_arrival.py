from unittest import TestCase
import numpy as np
from s2r_rebound import pair_arrival as p
class Arrival(TestCase):
    def test_order_unknown_on_tie(self):
        self.assertEqual(p.received(np.array([12,18,18,21]),18),0)
    def test_no_packet_yet(self):
        with self.assertRaises(ValueError):p.received(np.array([12,18,21]),12)
    def test_irregular_packets(self):
        self.assertEqual(p.received(np.array([12,13,15,18,30]),21),3)
