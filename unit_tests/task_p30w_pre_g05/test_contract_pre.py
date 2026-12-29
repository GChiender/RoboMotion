import unittest
import numpy as np
import mid_contract as c


class Contract(unittest.TestCase):
    def test_offline_codes_and_causality(self):
        case = list(c.design.design())[4]
        signal = c.source(case)
        v, off, _ = c.design.plan(case["rate"], case["history"], case["gap"], case["n"])
        got = c.shape(signal)
        np.testing.assert_equal(got, v)
        for end in (1, 9, 18, 19, 22, 249, off - 1, off + 14):
            np.testing.assert_equal(c.shape(signal[:end]), got[:end])
        self.assertEqual(len(np.unique(abs(got[off : off + 18]).astype("f"))), 18)

    def test_reject_invalid_code_or_shadow(self):
        case = next(c.design.design())
        signal = c.source(case)
        for bad in (
            np.array([], int),
            np.array([2]),
            np.array([False, True]),
            np.array([0.36]),
            np.array([np.nan]),
        ):
            with self.assertRaises(ValueError):
                c.shape(bad)
        for bad in (
            np.zeros(len(signal)),
            np.ones(len(signal) - 1),
            np.roll(c.shape(signal), 1),
        ):
            with self.assertRaises(ValueError):
                c.require(case, signal, bad)
        with self.assertRaises(ValueError):
            c.require(case, np.roll(signal, 1), np.roll(c.shape(signal), 1))
        with self.assertRaises(ValueError):
            c.source(dict(case, n=151, block=7))

    def test_cost_penalizes_hidden_rebound(self):
        flat = np.full(75, 0.0648)
        bump = flat.copy()
        bump[4] = 0
        self.assertEqual(c.angle_cost(flat, 0.0648), (0.0, 0.0))
        mean, final = c.angle_cost(bump, 0.0648)
        self.assertAlmostEqual(mean, 1 / 75)
        self.assertEqual(final, 0)
        with self.assertRaises(ValueError):
            c.angle_cost(bump[:-1], 0.0648)

    def test_full_trial_restores_zero(self):
        meta, curves = c.pair((0, next(c.design.design()), 0.7))
        self.assertEqual(meta["zero_exact"], 1)
        self.assertEqual(meta["active"], 18)
        self.assertEqual(meta["width"], 271)
        self.assertEqual(curves["qpos"].shape[0], 308)

    def test_terminal_uses_last_25_not_entire_tail(self):
        cmd = c.PLAN[0]
        decel = c.design.episode((cmd, 0.7))
        meta, _ = c.pair((0, cmd, 0.7))
        for key in ("final_deg", "error_deg", "area_deg"):
            self.assertAlmostEqual(decel[key], meta[key], places=10)
