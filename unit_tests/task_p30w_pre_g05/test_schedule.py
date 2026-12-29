import unittest
import numpy as np
import design_check as g


class Design(unittest.TestCase):
    def test_active_count_excludes_analytic_braking(self):
        for rate in [-0.36, 0.36]:
            _, end, idx = g.plan(rate, "opposite", 75, 150)
            np.testing.assert_array_equal(idx, np.arange(end, end + 18))

    def test_sequences_and_budget(self):
        cases = list(g.design())
        self.assertEqual(
            len(set((c["n"], c["history"], c["gap"], c["rate"]) for c in cases)), 200
        )
        for block in range(1, 5):
            for rate in [-0.36, 0.36]:
                group = [q for q in cases if q["block"] == block and q["rate"] == rate]
                self.assertEqual(len(group), 25)
                count = 0
                for c in group:
                    v, end, idx = g.plan(rate, c["history"], c["gap"], c["n"])
                    self.assertEqual(len(v) - idx[-1] - 1, 75)
                    self.assertAlmostEqual(v[idx].sum() * 0.02, 0.18 * rate)
                    count += len(idx)
                self.assertEqual(count, 450)

    def test_proposal_declines_unlisted_cases(self):
        for params in [
            (1.3, "same", 74, 150),
            (0.36, "none", 73, 150),
            (0.36, "other", 75, 155),
        ]:
            with self.assertRaises(ValueError):
                g.plan(*params)

    def test_stop_tail_verified(self):
        r = g.episode((next(g.design()), 0.7))
        self.assertEqual(r["active"], 18)
        self.assertEqual(r["total_ticks"], 65 + 150 + 18 + 75)
        self.assertEqual(r["outcome"], "complete")
        self.assertEqual(r["stop_ok"], 1)
        self.assertEqual(r["clips"], 0)
