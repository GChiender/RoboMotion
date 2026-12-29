import numpy as np
import unittest
import components as c


class Components(unittest.TestCase):
    def test_pressure_equivalent_includes_damping(self):
        q = np.array([0.25, 0.5])
        dq = np.array([1.0, -1.0])
        kp = np.array([80.0, 700.0])
        kd = np.array([9.0, 17.0])
        tau = np.array([7.0, -3.0])
        goal = c.equivalent(q, dq, kp, kd, tau)
        np.testing.assert_allclose((goal - q) * kp - kd * dq, tau, rtol=0, atol=1e-12)

    def test_rejected_tail_is_missing_not_zero(self):
        _, cases = c.tl.load()
        try:
            rows, run, archive = c.feedback(cases[1:], 0.9, 100)
        except ValueError as exc:
            self.fail(f"rejected trajectory lost before audit ({exc})")
        self.assertEqual(run["outcome"], "attitude_reject")
        self.assertEqual(run["ticks"], 2081)
        self.assertEqual(run["total_clips"], 2133)
        self.assertIsNone(run["final_deg"])
        self.assertEqual(rows[-1]["event"], "D07")
        self.assertIsNone(rows[-1]["err_600_deg"])
        self.assertEqual(len(archive["vel"]), 2081)
