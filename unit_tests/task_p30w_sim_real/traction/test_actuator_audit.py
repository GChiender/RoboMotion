"""SR12 actuator tests. All inputs are synthetic or archived C records."""
import unittest
import numpy as np

import actuator_audit as audit


class Actuator(unittest.TestCase):
    def test_known_delayed_torque(self):
        epoch = 1_797_054_590_000_000_000
        t = epoch + np.arange(50, dtype=np.int64)*2_000_000
        row = np.arange(10, 48)
        s = t[row] + np.where(row % 2, 100_001, 200_001)
        cmd = np.sin(np.arange(50))
        kd = np.where(np.arange(50) < 22, 3., 5.)
        dq = np.cos(row)
        tau = .5*kd[row-3]*(cmd[row-3]-dq)
        sweep = audit.profile(t, cmd, kd, s, dq, tau)
        best = min(sweep, key=lambda x: x['half_rmse'])
        self.assertEqual(best['lag'], 3)
        self.assertAlmostEqual(best['median_ms'], 6.150001, places=8)
        self.assertLess(best['half_rmse'], 1e-12)
        self.assertAlmostEqual(best['gain'], .5)
        self.assertGreater(best['unit_rmse'], 1)
        self.assertGreater(sweep[0]['half_rmse'], 1)
        self.assertIsNone(audit.profile(t, cmd*0, kd, s, dq*0, tau)[0]['gain'])

    def test_edge_bracket_and_censoring(self):
        t = np.arange(-3, 9)*2_000_000 + 100_000
        sig = np.array([0., 0, 0, 0, 0, .2, .8, .6, .2, .1, .1, .1])
        self.assertEqual(audit.first_cross(t, sig, .5), [4.1, 6.1])
        sig[7] = 0.
        self.assertIsNone(audit.first_cross(t, sig, .5))
        sig[7] = sig[2] = .8
        self.assertIsNone(audit.first_cross(t, sig, .5))
        sig[:] = 0
        sig[10:] = 1
        self.assertIsNone(audit.first_cross(t, sig, .5))

    def test_gap_invalidates_pairing(self):
        t = np.arange(20)*2_000_000
        for dt in (0, -1, 4_000_001):
            s = t.copy()
            s[8:] += dt-2_000_000
            with self.assertRaises(ValueError):
                audit.timeline(s, t, t)
        with self.assertRaises(ValueError):
            audit.timeline(t, t, t[::-1])
        self.assertEqual(audit.timeline(t, t, t)['board_max_ms'], 2.)

    def test_right001_reference(self):
        name = audit.NAMES[0]
        meta, data = audit.load_record(name)
        summary = audit.analyze(name, meta, data)
        self.assertEqual(summary["zero_board_ns"], 1797054597938301096)
        self.assertEqual(summary["echo_to_mit_ms"], 28.959)
        self.assertEqual(summary["walk_kd"], 3.)
        self.assertEqual(summary["rest_kd"], 5.)
        self.assertEqual(summary["axes"]["FL"]["start"]["tau_ms"], [4.121541, 6.11625])
        self.assertEqual(summary["dq_step"], 130/65536)
        self.assertEqual(summary["tau_step"], 100/65536)
        for axis in audit.AXES:
            rows = summary["axes"][axis]["phases"]["walk"]
            self.assertEqual(min(rows, key=lambda r: r["half_rmse"])["lag"], 3)
            self.assertAlmostEqual(rows[3]["gain"], .50, delta=.005)

    def test_faulty_input_rejected(self):
        name = audit.NAMES[0]
        meta, data = audit.load_record(name)
        for key, index, value in [("err_num", (2, 3), 2), ("dq", (30, 11), np.nan),
                                  ("raw_target", (2, 3, 6), 0),
                                  ("raw_target", (2, 3, 3), 1),
                                  ("target_fields", 1, "effort")]:
            change = data[key].copy()
            change[index] = value
            with self.assertRaises(ValueError, msg=key):
                audit.analyze(name, meta, {**data, key:change})
