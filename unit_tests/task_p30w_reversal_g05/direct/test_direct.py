from unittest import TestCase
from fixed_cases import schedule
from check_grid import warm
from baseline.short_history import observe
from direct.direct import Direct


class DirectCheck(TestCase):
    def test_peak(self):
        a, b, c = schedule("step", -1.3, 150, 13, 1, 150)
        r = observe(warm(0.9, a, Direct), b, c)
        self.assertEqual((r["stopped"], r["clips"], r["wheel_limit"]), (1, 0, 0))
        self.assertLess(r["rl_peak480_n"], 944.85)
        self.assertLess(abs(r["error"]), 2.1)

    def test_preserve_residual_spin(self):
        a, b, c = schedule("step", -1.3, 150, 2, 1, 150)
        r = observe(warm(0.9, a, Direct), b, c)
        self.assertEqual((r["stopped"], r["clips"], r["wheel_limit"]), (1, 0, 0))

    def test_no_mixed_or_shaped_modification(self):
        import numpy as np
        from brake_contact import BrakeContact
        from core_v03.controller import Q_STAND

        for restart in ([0.0, 0.0, -0.04], [0.1, 0.0, -1.3]):
            old, new = BrakeContact(), Direct()
            for cmd in (
                [[0.0, 0.0, -1.3]] * 150 + [[0.0, 0.0, 0.0]] * 24 + [restart] * 25
            ):
                args = (
                    np.array([0.0, 0.0, -0.5]),
                    np.array([0.0, 0.0, -1.0]),
                    Q_STAND,
                    np.zeros(16),
                    cmd,
                )
                np.testing.assert_array_equal(old.step(*args), new.step(*args))
