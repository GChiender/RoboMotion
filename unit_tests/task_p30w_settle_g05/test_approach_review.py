import unittest
import numpy as np
from approach_review import recover, verify, trace_table
from approach_waypoint import trial


class Reconstruction(unittest.TestCase):
    def test_delay_is_left_of_current_control_tick(self):
        q = np.zeros((8, 6))
        q[:, 5] = -1
        q[:, 2] = np.arange(1, 9)
        t = dict(packet=q, gyro=np.zeros((1, 3)), down=np.array([[0.0, 0.0, -1.0]]))
        position, rate = recover(t, 2)
        np.testing.assert_allclose(rate, [0, 4, 8])
        np.testing.assert_allclose(position, [0, 0.06, 0.20])

    def test_references_and_gap(self):
        for m in ("ramp", "horizon"):
            k = (1, 0.7, -1.3, 150, 45, 50)
            d, r = trial((m, ("nominal", k)))
            proof = verify(d, r)
            self.assertAlmostEqual(proof["entry"], r["first_error"], 9)
            self.assertGreater(proof["slower_steps"], 0)
            original = d["reference"].copy()
            for idx in (int(d["waypoint"]) - 1, int(d["waypoint"]), int(d["off"])):
                corrupt = original.copy()
                corrupt[idx] += 0.01
                with self.assertRaises((AssertionError, ValueError)):
                    verify({**d, "reference": corrupt}, r)

    def test_no_empty_join(self):
        with self.assertRaises(ValueError):
            trace_table({}, {})
