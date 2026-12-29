import unittest
import numpy as np
from archived_edges import scan, mark, jr


class Interval(unittest.TestCase):
    def make(self):
        time = np.arange(60, dtype=np.int64) * 2_000_000
        core = np.zeros((len(time), 16, 7))
        core[:, :, 3] = 1.0
        core[:, :, 5] = 5.0
        core[:, :, 6] = np.arange(len(time))[:, None]
        core[22:, 2, 0] = 1.0
        q = np.zeros((len(time), 16, 4))
        q[:, :, 2] = 4096.0
        q[25:, 2, 1] = 0.08
        return dict(
            joint_names=["axis" + str(k) for k in range(16)],
            state_send_ns=time + 100000,
            state_mono_ns=time + 120000,
            target_send_ns=time,
            target_mono_ns=time + 30000,
            state=q,
            state_fields=["position", "velocity", "state_num", "err_num"],
            target=core,
            target_fields=jr.CONTROL + ["heart"],
        )

    def test_detect_and_bracket(self):
        w = self.make()
        a = scan("example", w, 40000000, 100000000, True)
        self.assertEqual(len(a), 1)
        self.assertEqual(a[0]["joint"], "axis2")
        self.assertEqual(a[0]["status"], "estimated")
        self.assertAlmostEqual(a[0]["lower"], 4.1)
        self.assertAlmostEqual(a[0]["upper"], 6.1)

    def test_prior_and_gaps(self):
        w = self.make()
        w["target"][17:22, 2, 0] = 0.7
        self.assertEqual(
            scan("example", w, 40000000, 100000000, True)[0]["status"],
            "ambiguous_command",
        )
        w = self.make()
        w["state"][21, 2, 3] = 1
        self.assertEqual(
            scan("example", w, 40000000, 100000000, True)[0]["status"],
            "quality_boundary",
        )
        w = self.make()
        self.assertFalse(scan("example", w, 40000000, 100000000, False)[0]["eligible"])

    def test_censor_and_fields(self):
        w = self.make()
        self.assertFalse(mark(w, 45000000, 60000000))
        self.assertFalse(mark(w, 30000000, 44000000))
        w["target"][21, 2, 0] = np.nan
        with self.assertRaises(ValueError):
            mark(w, 30000000, 60000000)
