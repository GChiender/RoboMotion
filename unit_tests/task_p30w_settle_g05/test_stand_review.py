import unittest
import numpy as np
from review import BASE, rows, load_trace
from stand_review import recorded, inspect_nominal, counts, observations


class CheckTurns(unittest.TestCase):
    def test_direction_and_turn_count_from_stand(self):
        f = BASE / "stand"
        r = rows(f / "nominal.csv")[0]
        d = recorded(f, r)
        inspect_nominal(r, d)
        with self.assertRaises(ValueError):
            inspect_nominal(dict(r, final_deg=float(r["final_deg"]) + 360), d)
        with self.assertRaises(ValueError):
            inspect_nominal(dict(r, sha="0" * 64), d)
        y = d["yaw"].copy()
        y[7:] += 0.05
        with self.assertRaises(ValueError):
            inspect_nominal(r, dict(d, yaw=y))

    def test_repeated_three_turn_prefix_excluded(self):
        data = rows(BASE / "stand/nominal.csv")
        out = counts(data)
        self.assertEqual(out["unique"], 54)
        self.assertEqual(out["bad"], 5)
        with self.assertRaises(ValueError):
            counts([*data, data[0]])
        with self.assertRaises(ValueError):
            counts([dict(r, result="ok") for r in data])

    def test_cannot_add_future_imu_to_integral(self):
        f = BASE / "stand"
        r = rows(f / "nominal.csv")[0]
        d = recorded(f, r)
        x = observations(d, int(round(float(r["active_s"]) * 50)))
        self.assertEqual(x.shape[1], 6)
        q = dict(d, gyro=d["gyro"].copy())
        q["gyro"][5] = 0.0
        with self.assertRaises(ValueError):
            observations(q, int(round(float(r["active_s"]) * 50)))
