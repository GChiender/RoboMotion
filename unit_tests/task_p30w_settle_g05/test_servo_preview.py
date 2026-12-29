import numpy as np
import unittest
from servo_preview import position_change
from hip_preview import change, DT


class ServoPreview(unittest.TestCase):
    def test_equivalent_displacement_and_refusal(self):
        kp, kd = np.array([415.0, 400, 450, 420]), np.array([30.0, 20, 30, 40])
        for s in [-1, 1]:
            x = position_change(s * 0.1, kp, kd)
            np.testing.assert_allclose(kp * x, (kp + kd / DT) * change(s * 0.1))
        for a, b in [(np.zeros(4), kd), (kp, -kd), (kp, kd * np.nan)]:
            with self.assertRaises(ValueError):
                position_change(0.1, a, b)
