import unittest
import numpy as np
from restart_join import Join
from core_v01.controller import Q_STAND


def advance(c, z):
    return c.step(np.zeros(3), [0.0, 0.0, -1.0], Q_STAND, np.zeros(16), (0.0, 0.0, z))


class Restart(unittest.TestCase):
    def test_no_phase_jump_at_quiet_gate(self):
        offsets = []
        for gap in (33, 34):
            c = Join("phase")
            for u in [-1.3] * 150 + [0.0] * gap + [-1.3]:
                advance(c, u)
            offsets.append(c.offset)
        self.assertLess(abs(offsets[1] - offsets[0]), 0.01, offsets)

    def test_left_template_keeps_its_own_clock(self):
        a, b = Join("split"), Join("phase")
        for z in [-1.3] * 150 + [0.0] * 36 + [1.3] * 150 + [0.0] * 75:
            np.testing.assert_array_equal(advance(a, z), advance(b, z))
            self.assertEqual(a.angle, b.angle)

    def test_end_of_cosine(self):
        from fixed_cases import warm, schedule
        from scan_join import finish

        for rate, sign, n in [(-1.3, 1, 41), (0.18, 1, 56)]:
            before, after, stand = schedule("cosine", rate, 150, n, sign, 150)
            res = finish(warm("settled", 0.9, before), after, stand)
            self.assertEqual(
                (res["clips"], res["wheel_limit"], res["stopped"]), (0, 0, 1)
            )

    def test_wrap_and_fade(self):
        from restart_join import rest_phase

        for v in [0.0, 0.5, -0.5, 0.26]:
            self.assertAlmostEqual(rest_phase(v, 5, 2), rest_phase(v + 1, 5, 2))
            self.assertEqual(rest_phase(v, 25, 2), 0.0)
        self.assertLess(
            abs(rest_phase(0.5 - 1e-7, 0, 2) - rest_phase(-0.5 + 1e-7, 0, 2)), 3e-7
        )

    def test_clock_carries_lag_and_stays_monotone(self):
        c = Join("settled")
        for z in [-0.18] * 150 + [0.0] * 15:
            advance(c, z)
        values = []
        for _ in range(60):
            advance(c, -1.3)
            values.append(c.angle)
        self.assertGreater(abs(c.offset), 0.01)
        self.assertGreater(c.lag, 0.1)
        delta = np.diff(np.unwrap(np.r_[0.0, values] * 2 * np.pi)) / (2 * np.pi)
        self.assertGreater(delta.min(), 0.0)
        self.assertLess(delta.max(), 0.05)

    def test_first_turn_and_accepted_commands_unchanged(self):
        a, b = Join("settled"), Join("carrier")
        for i, z in enumerate([-1.3] * 150 + [0.0] * 36 + [-1.3] * 150 + [0.0] * 75):
            u, v = advance(a, z), advance(b, z)
            if i < 186:
                np.testing.assert_array_equal(u, v)
            self.assertEqual(a.command_ref, z)
            np.testing.assert_array_equal(a.velocity, b.velocity)
            np.testing.assert_array_equal(u[:, 3:], v[:, 3:])
        a.reset()
        self.assertEqual(
            (a.lag, a.gap, a.previous_request, a.turn_tail), (0.0, 0, 0.0, False)
        )
        np.testing.assert_array_equal(advance(a, -1.3), advance(Join("carrier"), -1.3))

    def test_mid_template_and_mixed_mode(self):
        a, b = Join("settled"), Join("phase")
        for z in [-1.3] * 150 + [0.0] * 36 + [-0.36] * 40:
            np.testing.assert_array_equal(advance(a, z), advance(b, z))
        a.step(np.zeros(3), [0.0, 0.0, -1.0], Q_STAND, np.zeros(16), (0.1, 0.0, -0.3))
        self.assertFalse(a.turn_tail or a.restarting)

    def test_protection(self):
        for z in [1.31, float("nan"), float("inf")]:
            with self.assertRaises(ValueError):
                advance(Join("settled"), z)
        with self.assertRaises(ValueError):
            Join("settled").step(
                np.zeros(3), [0.0, 0.0, -0.6], Q_STAND, np.zeros(16), (0.0, 0.0, -1.3)
            )

    def test_forecast_keeps_safety_and_motion_on_paired_cases(self):
        from fixed_cases import warm, schedule, keycase
        from scan_join import finish

        for shape in ("step", "smooth"):
            before, after, stand = schedule(*keycase(shape))
            result = finish(warm("forecast", 0.9, before), after, stand)
            self.assertEqual((result["outcome"], result["stopped"]), ("complete", 1))
            self.assertEqual(
                (
                    result["clips"],
                    result["pre"],
                    result["wheel_limit"],
                    result["ref_change_deg"],
                ),
                (0, 0, 0, 0),
            )
            self.assertLess(abs(result["error"]), 5.0)

    def test_forecast_stand_and_restart_before_blend_reaches_zero(self):
        from fixed_cases import warm, schedule
        from scan_join import finish

        for shape, rate, gap in [
            ("cosine", 0.18, 56),
            ("cosine", -1.3, 41),
            ("step", -1.3, 23),
        ]:
            before, after, stand = schedule(shape, rate, 150, gap, 1, 150)
            w = warm("forecast", 0.9, before)
            res = finish(w, after, stand)
            self.assertEqual(
                (res["stopped"], res["clips"], res["wheel_limit"]), (1, 0, 0)
            )
            if shape == "cosine":
                self.assertGreater(w.controller.tail_changes, 0)
