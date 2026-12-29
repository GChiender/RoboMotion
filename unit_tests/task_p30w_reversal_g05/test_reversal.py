import unittest
from fixed_cases import schedule
from check_grid import warm
from scan_join import finish
from reverse import Reverse


class Reversal(unittest.TestCase):
    def test_twenty_ms_turn(self):
        a, b, c = schedule("step", -1.3, 150, 1, -1, 150)
        r = finish(warm(0.9, a, Reverse), b, c)
        self.assertEqual(
            (r["stopped"], r["clips"], r["wheel_limit"], r["ref_change_deg"]),
            (1, 0, 0, 0),
        )
        self.assertLess(abs(r["error"]), 2.0)


class StartClock(unittest.TestCase):
    def test_direct_to_small_request(self):
        import numpy as np
        from test_handover import apply
        from integrated import Integrated

        c = Integrated()
        for z in [-1.3] * 150 + [0.0] * 9:
            apply(c, z)
        with np.errstate(divide="ignore", invalid="ignore"):
            apply(c, -0.04)
        self.assertGreater(c.start_ticks, 0)


class PhaseCases(unittest.TestCase):
    def test_right_at_adjacent_phases(self):
        from joined import Joined

        for n in [156, 157, 166]:
            with self.subTest(n=n):
                a, b, c = schedule("step", 1.3, n, 1, -1, 150)
                r = finish(warm(0.9, a, Joined), b, c)
                self.assertEqual(
                    (r["stopped"], r["clips"], r["wheel_limit"]), (1, 0, 0)
                )


class PitchDemand(unittest.TestCase):
    def test_left_rear_preload(self):
        from joined import Joined

        r, s, stand = schedule("step", 1.3, 168, 1, -1, 150)
        data = finish(warm(0.7, r, Joined), s, stand)
        self.assertEqual(
            (data["stopped"], data["clips"], data["wheel_limit"]), (1, 0, 0)
        )


class ControllerInvariants(unittest.TestCase):
    def test_signed_discrete_stopping_arc(self):
        import numpy as np
        from reverse import brake_arc

        for v0 in (-1.30, -1.18, -0.36, 0.0, 0.04, 0.1, 0.67, 1.3):
            v = v0
            total = 0.0
            for _ in range(14):
                v += np.clip(-v, -0.1, 0.1)
                total += v * 0.02
            self.assertAlmostEqual(brake_arc(v0), total)

    def test_gyro_projection(self):
        from reverse import yaw_rate
        import numpy as np

        sin, cos = np.sin, np.cos
        roll, pitch, rate = 0.1, -0.2, 1.23
        down = np.array([sin(pitch), -sin(roll) * cos(pitch), -cos(roll) * cos(pitch)])
        self.assertAlmostEqual(yaw_rate(-down * rate, down), rate)

    def test_reversal_feedback_and_release(self):
        from joined import Joined
        import numpy as np

        for sign in [1, -1]:
            w = warm(0.9, [], Joined)
            c = w.controller
            expected = 0.0
            active = False
            for z in [sign * 1.3] * 150 + [0.0] + [-sign * 1.3] * 80:
                u = w.step([0.0, 0.0, z])
                expected += np.clip(z - expected, -0.1, 0.1)
                self.assertEqual(c.velocity[2], expected)
                self.assertEqual(c.command_ref, z)
                self.assertTrue(np.all(u[:, 5] > 0))
                self.assertLessEqual(abs(u[12:, 1]).max(), 15.0)
                active |= bool(c.boost)
            self.assertTrue(active)
            w.step([0.0, 0.0, 0.0])
            self.assertEqual((c.boost, c.debt, c.flip, c.reversing), (0.0, 0.0, 0, 0))
            c.reset()
            self.assertEqual((c.incoming, c.start_ticks, c.pitch_bounds), (0.0, 0, 0))

    def test_invalid_inputs_and_attitude(self):
        from test_handover import apply
        from joined import Joined
        import numpy as np

        for z, g in [(1.301, -1.0), (np.nan, -1.0), (np.inf, -1.0), (0.2, -0.55)]:
            with self.assertRaises(ValueError):
                apply(Joined(), z, g=g)

    def test_straight_and_slow_inputs(self):
        from joined import Joined
        from brake_contact import BrakeContact
        from test_handover import apply
        import numpy as np

        for x in (0.0, 0.1):
            old, new = BrakeContact(), Joined()
            for z in [-0.18] * 35 + [0.0] + [0.18] * 45 + [0.0] * 12:
                np.testing.assert_array_equal(apply(old, z, x=x), apply(new, z, x=x))
                self.assertFalse(new.flip)

    def test_frozen_gyro_exhausted_room(self):
        from joined import Joined
        from test_handover import apply

        for sign in [1, -1]:
            c = Joined()
            for z in [sign * 1.3] * 150 + [0.0] + [-sign * 1.3] * 80:
                u = apply(c, z)
            self.assertEqual(max(abs(u[12:, 1])), 15)
            self.assertEqual(c.boost, 0.0)
            apply(c, 0.0)
            self.assertEqual((c.flip, c.debt), (0, 0.0))
