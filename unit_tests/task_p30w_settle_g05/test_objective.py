"""Check the unmodified G05 cost with predeclared direction probes, without training."""

import unittest
import numpy as np
from objective import cost, run_one, jobs, compare_directions, PARAM, LIMIT


class CostEvidence(unittest.TestCase):
    def test_terminal_reset_and_speed(self):
        u = np.ones((18, 16)) * LIMIT * 0.125
        arc = np.full(75, 0.5 * PARAM["yaw_normalizer_rad"])
        speeds = np.zeros((18, 3))
        speeds[1, 0] = 0.4
        out = cost(speeds, u, arc, np.array([0.003, 0, 0, 0, 0, 0.012]))
        jump = 0.1 * (0.125**2)
        self.assertAlmostEqual(out["stop_cost"], 0.3)
        self.assertAlmostEqual(out["trajectory"], 0.25)
        self.assertAlmostEqual(out["terminal"], 0.25)
        self.assertAlmostEqual(out["reset"], jump)
        self.assertAlmostEqual(out["variation"], jump)
        self.assertAlmostEqual(out["total"], 1.8 + 2 * jump)
        self.assertAlmostEqual(
            out["discounted_return"],
            -(jump + PARAM["gamma"] + (jump + 0.8) * PARAM["gamma"] ** 17),
        )
        for q in (arc[1:], arc * np.nan, arc[:, None]):
            with self.assertRaises(ValueError):
                cost(speeds, u, q, np.zeros(6))
        altered = u.copy()
        altered[-1] *= -1.5
        with self.assertRaises(ValueError):
            cost(speeds, altered, arc, np.zeros(6))

    def test_pairs_are_exhaustive_and_recover_baseline(self):
        batch = jobs()
        self.assertEqual(len(batch), 600)
        values = run_one(batch[0])
        self.assertEqual(len(values), 31)
        self.assertEqual(sum(r["issue"] for r in values), 0)
        self.assertEqual(values[0]["mode"], "none")
        self.assertAlmostEqual(values[0]["total"], float(batch[0][0]["total"]))
        self.assertEqual(len(compare_directions(values, partial=True)), 30)
        with self.assertRaises(ValueError):
            compare_directions(values[:-1], partial=True)

    def test_reject_motion_flag_baseline_mismatch_and_nonfinite_score(self):
        v = run_one(jobs()[1])
        for field, value in [
            ("issue", 1),
            ("case", 202),
            ("discounted_return", np.nan),
            ("total", 0.0),
            ("final", 1.3),
        ]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                compare_directions([v[0], {**v[1], field: value}, *v[2:]], partial=True)
