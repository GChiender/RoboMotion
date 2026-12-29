import unittest
import numpy as np
from joined import Joined
from arc_contact import Contact
from check_grid import warm
from torque.substeps import trace
from fixed_cases import schedule


class Impacts(unittest.TestCase):
    def examine(self, shape, n, g):
        a, b, c = schedule(shape, -1.3, n, g, 1, n)
        peaks = []
        for control in [Joined, Contact]:
            world = warm(0.9, a, control)
            outcome, d, raw = trace(world, b, len(b), c)
            self.assertEqual(outcome, "complete")
            self.assertFalse(np.any(world.saturation))
            self.assertLess(np.abs(d["mit"][:, 12:, 1]).max(), 15)
            f = raw["normal"]
            if control is Joined:
                start = f[:960].copy()
                accepted = d["accepted"].copy()
            else:
                np.testing.assert_array_equal(f[:960], start)
                np.testing.assert_array_equal(d["accepted"], accepted)
            peaks.append(f[:, 2].max())
        self.assertLess(peaks[1], peaks[0])

    def test_direct(self):
        self.examine("step", 150, 13)

    def test_shaped(self):
        self.examine("smooth", 250, 10)
