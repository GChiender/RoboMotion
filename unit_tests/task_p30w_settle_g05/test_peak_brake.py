import unittest
import numpy as np
from peak_brake import adjustment, project_wheels, PREVIEW
from core_v03.controller import SIDE, ROLL, TRACK
from reverse import WHEEL_LIMIT


class MeasuredRate(unittest.TestCase):
    def test_forecast_and_direction(self):
        self.assertAlmostEqual(PREVIEW, 0.029)
        for s in (-1, 1):
            a, b = 1.107 * s, 1.219 * s
            u = adjustment(s, np.array([a, a]), np.array([b, b]), 1.0)
            self.assertAlmostEqual(u, s * (1.219 + 0.112 * 1.45 - 1.3))
            self.assertEqual(
                adjustment(-s, np.array([a, a]), np.array([b, b]), 1.0), 0.0
            )
            self.assertEqual(
                adjustment(s, np.array([b, b]), np.array([a, a]), 1.0), 0.0
            )
            self.assertEqual(adjustment(s, None, np.array([a, a]), 1.0), 0.0)
            self.assertAlmostEqual(
                adjustment(s, np.array([a, a]), np.array([a, b]), 3.0), s * 0.1
            )

    def test_projected_wheels_keep_common_mode_and_margin(self):
        u = np.array([14.98, -3, 5, -8.0])
        v = project_wheels(u, 0.1)
        self.assertLess(float(np.max(abs(v))), WHEEL_LIMIT)
        self.assertAlmostEqual(float(v.mean()), float(u.mean()))
        self.assertGreater(v[0] - u[0], 0.0)
        self.assertTrue(np.array_equal(u, project_wheels(u, 0.0)))
        np.testing.assert_allclose(
            project_wheels(np.zeros(4), -0.1), -SIDE * TRACK * ROLL * 0.1
        )
        with self.assertRaises(ValueError):
            project_wheels(np.full(4, np.nan), 0.1)
