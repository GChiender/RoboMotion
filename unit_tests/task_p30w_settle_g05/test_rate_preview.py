import numpy as np
import unittest
from rate_preview import response


class Prediction(unittest.TestCase):
    def test_preview_before_slow_command(self):
        prev = np.full(2, -1.0077)
        now = np.full(2, -1.1034)
        self.assertLess(response(-1.0, prev, now, False, 0.04), 0.0)
        self.assertEqual(response(1.0, prev, now, False, 0.04), 0.0)
        self.assertEqual(response(-1.0, prev, now * 0.5, False, 0.04), 0.0)
        self.assertEqual(response(-1.0, None, now, True, 0.04), 0.0)
        self.assertEqual(response(-1.0, now, prev, True, 0.04), 0.0)
        self.assertGreaterEqual(response(-1.0, -prev, now, True, 0.04), -0.2)
