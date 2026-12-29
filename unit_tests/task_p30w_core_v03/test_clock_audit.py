import unittest
import numpy as np
from signals import PAIRS, real, recording


class TestClockAudit(unittest.TestCase):
    def test_zero_delay(self):
        from clock_audit import drive

        a = real.checked(real.MEASURED, real.SHA)
        for key in PAIRS:
            d = recording(key)
            v = drive(a, d["board_ns"], 0)
            np.testing.assert_array_equal(v, d["u"])
            with self.assertRaises(ValueError):
                drive(a, d["board_ns"], -1)

    def test_no_future(self):
        from clock_audit import drive

        a = real.checked(real.MEASURED, real.SHA)
        d = recording("first")
        t = d["board_ns"]
        k = 125
        b = dict(a, cmd=a["cmd"].copy())
        b["cmd"][a["cmd_board_ns"] > t[k] - 8_000_000, 2] = 0
        np.testing.assert_array_equal(
            drive(a, t, 8_000_000)[: k + 1], drive(b, t, 8_000_000)[: k + 1]
        )

    def test_board_issues(self):
        from clock_audit import quality

        q = quality()
        self.assertEqual(
            [k["status"] for k in q["source"]],
            ["exported", "exported", "incomplete", "incomplete"],
        )
        self.assertEqual([i["over20"] for i in q["pairs"]], [0, 5])

    def test_short_ineligible(self):
        from clock_audit import transient

        r, _ = transient()
        self.assertAlmostEqual(r["request_s"], 0.36, places=3)
        self.assertFalse(r["cadence_eligible"])
        self.assertEqual(len(r["models"]), 3)
