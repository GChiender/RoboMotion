import unittest

if __package__:
    from .drift import Drift
else:
    from drift import Drift
import numpy as np
from brake_contact import BrakeContact
from check_grid import warm
from fixed_cases import schedule
from scan_join import finish


class DriftTests(unittest.TestCase):
    def test_shape_peak(self):
        a, b, d = schedule("smooth", -1.3, 250, 6, 1, 250)
        r = finish(warm(0.9, a, Drift), b, d)
        self.assertEqual((r["stopped"], r["clips"], r["wheel_limit"]), (1, 0, 0))
        self.assertLess(r["peak_xy_m"], 0.12222)

    def test_prefix_and_first_swing_unchanged(self):
        a, b, d = schedule("smooth", -1.3, 250, 6, 1, 250)
        w, v = [warm(0.9, a, cls) for cls in [BrakeContact, Drift]]
        np.testing.assert_array_equal(w.data.qpos, v.data.qpos)
        for z in b[:23]:
            np.testing.assert_array_equal(w.step((0.0, 0.0, z)), v.step((0.0, 0.0, z)))

    def test_step_and_rested_unchanged(self):
        for kind, n, gap in [("step", 150, 8), ("smooth", 250, 39)]:
            a, b, d = schedule(kind, -1.3, n, gap, 1, n)
            w, v = [warm(0.9, a, cls) for cls in [BrakeContact, Drift]]
            for z in b[:70]:
                np.testing.assert_array_equal(
                    w.step((0.0, 0.0, z)), v.step((0.0, 0.0, z))
                )
