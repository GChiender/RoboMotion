import unittest
from one_step import measured
from last_hold import keep
from queue_suite import setup
from core_v03.controller import DT, LOW


class Quantized(unittest.TestCase):
    def test_minimum_increment(self):
        for s in (-1, 1):
            d, w = s * 0.009, s * 0.33
            self.assertTrue(keep(s, d, w, -0.5 * s * LOW * DT))
            self.assertFalse(measured(s, d, w, -0.5 * s * LOW * DT))
            self.assertTrue(measured(s, d, w, -s * LOW * DT))
            self.assertFalse(measured(s, d, w, s * LOW * DT))
            self.assertFalse(measured(s, d, w, None))

    def test_registry(self):
        from one_step import Conservative

        self.assertIs(setup("quantum")[1], Conservative)
