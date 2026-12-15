import unittest
import numpy as np
from s2r_earlystop import turn_math as math


class BranchClock(unittest.TestCase):
    def test_no_future(self):
        self.assertEqual(math.latest(np.array([0, 5, 10]), 9, 4), 1)

    def test_equal_time(self):
        self.assertEqual(math.latest(np.array([0, 5, 10]), 5, 4), 1)

    def test_clock_fault(self):
        for stamps, at in [([0, 5, 10], -1), ([0, 5, 10], 15), ([0, 5, 5], 5)]:
            with self.assertRaises(ValueError):
                math.latest(np.array(stamps), at, 4)

    def test_independent_groups(self):
        vi = np.arange(6, 22)[::-1]
        v = np.zeros(22)
        for mask in range(16):
            out = math.seed(v, vi, np.ones(3), np.arange(1, 17), mask)
            self.assertFalse(np.any(out[:3]))
            np.testing.assert_array_equal(out[3:6], int(bool(mask & 1)))
            np.testing.assert_array_equal(out[vi[:12]], np.arange(1, 13) * bool(mask & 2))
            np.testing.assert_array_equal(out[vi[12:]], np.arange(13, 17) * bool(mask & 4))
        self.assertFalse(v.any())

    def test_missing_axis(self):
        with self.assertRaises(ValueError):
            math.seed(np.zeros(22), np.arange(6, 22), np.ones(3), np.zeros(15), 15)

    def test_split_interaction(self):
        x = np.array([2 + (m & 1) + 4 * ((m & 10) == 10) for m in range(16)])
        np.testing.assert_allclose(math.effects(x), [1, 2, 0, 2])

    def test_missing_branch(self):
        with self.assertRaises(ValueError):
            math.effects(np.arange(15))

    def test_delivery(self):
        from s2r_pivot.tapes import combined
        t = np.arange(4, 10, dtype=np.int64)
        delay = np.r_[[2]*4, [0]*12]
        sim = np.zeros((len(t), 16, 6))
        tx = np.array([0, 4, 6, 8, 10])
        u = np.broadcast_to(tx[:, None, None], (len(tx), 16, 6))
        tape = combined(t, delay, 5, sim, tx, u, 'all')
        np.testing.assert_array_equal(tape[:, 0, 0], [0, 0, 0, 0, 6, 6])
        np.testing.assert_array_equal(tape[:, 4, 0], [0, 0, 6, 6, 8, 8])


class BrakeWindow(unittest.TestCase):
    def test_no_true_heading_reset(self):
        # Truth prefixes with opposite signs must not alter the predicted angle.
        for measured in [-2., 4.]:
            self.assertEqual(math.full_angle(0.25, 1.5, measured, measured+1., 1.), 1.75)

    def test_reject_wrong_overlap(self):
        with self.assertRaises(ValueError):
            math.full_angle(0.25, 1.5, 0.3, 2., 1.)

    def test_nonfinite(self):
        with self.assertRaises(ValueError):
            math.full_angle(np.nan, 1.5, 0.3, 1.3, 1.)

    def test_constant_rate_sign_and_units(self):
        self.assertAlmostEqual(math.hold(-np.pi), -54.)

    def test_gyro_rows_reject_missing_event(self):
        from s2r_earlystop.turn_run import gyro_rows
        with self.assertRaises(ValueError):
            gyro_rows([])


class CausalInputs(unittest.TestCase):
    def test_gyro_only_ignores_joint_measurement(self):
        v = np.linspace(-2, 2, 22)
        vi = np.arange(6, 22)
        gyro = np.array([1., -2., 3.])
        a = math.seed(v, vi, gyro, np.zeros(16), 1)
        b = math.seed(v, vi, gyro, np.repeat(-100., 16), 1)
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(a[vi], v[vi])
        np.testing.assert_array_equal(a[:3], v[:3])

    def test_tape_invariance_under_future_perturbation(self):
        from s2r_pivot.tapes import combined
        t = np.arange(8, dtype=np.int64)
        tx = np.arange(-5, 13, 2, dtype=np.int64)
        delay = np.r_[[4]*4, [0]*12]
        sim = np.zeros((len(t), 16, 6))
        u = np.ones((len(tx), 16, 6))
        a = combined(t, delay, 1, sim, tx, u, 'all')
        u[tx > 3] += 100
        b = combined(t, delay, 1, sim, tx, u, 'all')
        np.testing.assert_array_equal(a[t <= 3], b[t <= 3])
        np.testing.assert_array_equal(a[:, :4], b[:, :4])
        self.assertTrue(np.any(a != b))

    def test_gyro_effect_is_algebraically_closed(self):
        v = np.array([(n*n-11)*1e-3 for n in range(16)])
        self.assertAlmostEqual(sum(math.effects(v)), v[15]-v[0])
