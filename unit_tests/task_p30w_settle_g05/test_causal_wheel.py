import unittest
import numpy as np
from causal_wheel import command, encode, projection_check
from core_v03.controller import SIDE


class CausalWheel(unittest.TestCase):
    def setUp(self):
        self.f = np.tile(encode([0.0, 0.0, 0.36], [0.0, 0.0, -1.0], 0.36), (5, 1))

    def test_current_request_unobserved_by_gyro(self):
        self.f[-1, -1] = 0.18
        for rule in ["single", "four", "zero"]:
            np.testing.assert_array_equal(command(self.f, rule), np.zeros(16))

    def test_previous_rate_and_symmetry(self):
        self.f[-1, 2] = 0.1
        x = command(self.f, "single")
        np.testing.assert_array_equal(x[:12], np.zeros(12))
        np.testing.assert_allclose(x[12:], 0.2 * SIDE)
        self.f[:, [2, 6]] *= -1
        np.testing.assert_allclose(command(self.f, "single"), -x)

    def test_average_uses_older_timestamps(self):
        self.f[1:4, 2] = 0.1
        np.testing.assert_array_equal(command(self.f, "single"), 0.0)
        np.testing.assert_allclose(command(self.f, "four")[12:], 0.2 * SIDE)
        self.f[0, 2] = np.nan
        with self.assertRaises(ValueError):
            command(self.f, "four")

    def test_no_bad_orientation_or_history(self):
        with self.assertRaises(ValueError):
            command(self.f[:4], "single")
        with self.assertRaises(ValueError):
            command(self.f, "unknown")
        self.f[-1, 5] = 0
        with self.assertRaises(ValueError):
            command(self.f, "four")

    def test_cannot_skip_slew_or_leak_into_legs(self):
        raw = np.zeros((18, 16))
        raw[:9, 12:] = 0.2
        raw[9:, 12:] = -0.2
        applied = 0.15 * np.tanh(raw)
        with self.assertRaises(ValueError):
            projection_check(raw, applied)
        applied[9, 12:] = applied[8, 12:] - 0.0375
        projection_check(raw, applied)
        raw[-1, 1] = 1.0e-5
        with self.assertRaises(ValueError):
            projection_check(raw, applied)
