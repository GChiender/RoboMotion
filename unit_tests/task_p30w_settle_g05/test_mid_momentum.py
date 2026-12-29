import unittest
import numpy as np
from mid_momentum import jobs, collect, analyze, decomposition, verify_shape


class Momentum(unittest.TestCase):
    def test_locked_body_and_joint_sign(self):
        v = np.zeros((6, 22))
        v[:, 5] = 0.3
        a = np.zeros_like(v)
        a[:, 5] = 2
        a[:, 6] = 0.25
        n = np.tile([0.0, 0.0, 1.0], (6, 1))
        v[2:, 6] = 0.8
        d = decomposition(v, a, n, np.arange(6, 22))
        np.testing.assert_allclose(d["spin"], [0.30, 0.30, 0.40, 0.40, 0.40, 0.40])
        np.testing.assert_allclose(d["hip"], [0, 0, -0.1, -0.1, -0.1, -0.1])
        np.testing.assert_allclose(d["body_rate"], 0.30)
        for k in ("thigh", "calf", "wheel", "tilt"):
            np.testing.assert_allclose(d[k], 0.0)
        with self.assertRaises(ValueError):
            decomposition(v, a, n, np.arange(16))
        a[:, 5] = 0
        with self.assertRaises(ValueError):
            decomposition(v, a, n, np.arange(6, 22))

    def test_measurement(self):
        a = jobs()
        self.assertEqual(len(a), 1200)
        self.assertEqual({j[0] for j in a}, {"nominal", "all_4ms"})
        for label in ("nominal", "all_4ms"):
            j = next(t for t in a if t[0] == label and t[1] == 88 and t[3] == 0.9)
            z = collect(j)
            r = analyze(j, z)
            self.assertEqual(len(r), 2)
            self.assertTrue(all(abs(x["angle"] - x["reconstructed"]) < 0.01 for x in r))
            self.assertTrue(
                r[1]["angle"] < -1 if label == "nominal" else r[1]["angle"] > 1
            )
            broken = {**z, "moment": z["moment"].copy()}
            broken["moment"][42, 1] += 0.1
            with self.assertRaises(ValueError):
                analyze(j, broken)
            with self.assertRaises(ValueError):
                verify_shape({**z, "A": z["A"][1:]})
