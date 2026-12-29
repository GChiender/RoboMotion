import unittest
from mit_review import compare, match, delta


class Review(unittest.TestCase):
    def test_any_channel_change_fails(self):
        match({"x": "1", "y": "Z"}, {"x": 1, "y": "Z"})
        for a in ({"x": 1}, {"x": 2, "y": "Z"}, {"x": 1, "y": "z"}):
            with self.assertRaises(ValueError):
                match({"x": "1", "y": "Z"}, a)

    def test_keep_degradation_and_signed_yaw(self):
        x = {
            "imu_n": 120,
            "state_n": 300,
            "actual_deg": 7.2,
            "start_ms": 0,
            "end_ms": 600,
            "source": "exported",
        }
        a = {
            **x,
            "yaw_delta_deg": -1.5,
            "leg_rmse": 0.08,
            "wheel_rmse": 0.9,
            "gyro_z": 0.13,
        }
        b = {
            **x,
            "yaw_delta_deg": 1.3,
            "leg_rmse": 0.09,
            "wheel_rmse": 0.5,
            "gyro_z": 0.04,
        }
        w = compare(a, b)
        self.assertAlmostEqual(w["yaw_gain"], 0.2)
        self.assertAlmostEqual(w["leg_gain"], -0.01)
        self.assertEqual(w["improved_all"], 0)
        self.assertEqual(w["crosses"], 1)
        for m in (
            {"source": "incomplete"},
            {"state_n": 311},
            {"actual_deg": 7.25},
            {"end_ms": 200},
        ):
            with self.assertRaises(ValueError):
                compare(a, {**b, **m})
        self.assertEqual(delta(1.5, -1.5), 0)
