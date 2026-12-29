import unittest
import numpy as np
import input_replay as ir


class Replacement(unittest.TestCase):
    def test_inflight_delay_respected(self):
        ref = np.zeros((12, 16, 6))
        native = np.ones_like(ref)
        out = ir.substitute(ref, native, "legs", np.r_[[8] * 4, [0] * 12])
        self.assertEqual(out[:8, :4].sum(), 0)
        self.assertEqual(out[8:, :4].sum(), 4 * 4 * 6)
        self.assertEqual(out[:, 4:12].sum(), 12 * 8 * 6)
        self.assertEqual(out[:, 12:].sum(), 0)
        self.assertEqual(ref.sum(), 0)
