import unittest
import numpy as np
import signals as s
import json
from core_v03.controller import Controller, TURNS
from test_control03 import roll
from build import build


class Evaluation(unittest.TestCase):
    def test_B4_rebuild_calibration(self):
        expected = build()
        for name, sign in (("left", 1), ("right", -1)):
            f, w = TURNS[sign]
            self.assertEqual(f, expected[name]["hz"])
            np.testing.assert_array_equal(w, expected[name]["coeff"])
            self.assertFalse(w.flags.writeable)
            self.assertEqual(expected[name]["lead"], [0.014] * 4 + [0.01] * 12)

    def test_B4_phase_equivalent(self):
        d = s.recording("first")
        m = s.scores(d, s.reference("first"))[0]
        self.assertEqual(m["equivalent_phase"]["pairs"], 66)
        self.assertAlmostEqual(m["equivalent_phase"]["relative_deg"], 38.292, places=3)
        self.assertAlmostEqual(m["cmd_phase"]["relative_deg"], 79.626, places=3)
        self.assertAlmostEqual(m["phase"]["relative_deg"], 46.35, places=2)
        json.dumps(m, allow_nan=False)

    def test_B4_slow_only_diagnostic(self):
        import diagnostic

        rows = diagnostic.slow()
        self.assertEqual(set(rows), {"CL2", "CL3", "CR1", "CR2"})
        for x in rows.values():
            self.assertEqual(x["status"], "aborted")
            self.assertGreater(x["feedback_hz"], 0.5)
            self.assertLess(x["feedback_hz"], 0.75)
            self.assertAlmostEqual(abs(x["command"]), 0.18, places=6)
            self.assertFalse(x["training"])

    def test_B4_change_sides(self):
        c = Controller()
        for sign in (1, -1):
            y = roll(c, (0, 0, sign * 1.3), 200)
            self.assertLessEqual(abs(y[:, 12:, 1]).max(), 15)
            self.assertTrue(np.isfinite(y).all())
            self.assertTrue((y[:, :12, 5] == 110).all())
            self.assertTrue((y[:, 12:, 5] == 60).all())
        z = roll(c, (0, 0, 0), 120, "stand")
        self.assertTrue((z[-1, 12:, 1] == 0).all())

    def test_B4_arc_preserves_gait(self):
        from core_v02.controller import Controller as Prior

        for cmd in (
            (0.1, 0.0, 0.18),
            (0.4, 0.0, -0.36),
            (-0.2, 0.0, 0.36),
            (0.3, 0.1, 0.18),
        ):
            a, b = Controller(), Prior()
            np.testing.assert_array_equal(roll(a, cmd, 150), roll(b, cmd, 150))
            np.testing.assert_array_equal(
                roll(a, (0.0, 0.0, 0.0), 75, "stand"),
                roll(b, (0.0, 0.0, 0.0), 75, "stand"),
            )

    def test_B4_leak_identification(self):
        from trim import estimate

        # A perfectly matched reference needs zero leakage.
        self.assertEqual(estimate(1.3, (0.0, 0.12, 1.3), (0.03, 0.015, 1.27), 2.0), 0.0)
        v = estimate(1.29, (0.0, 0.12, 1.3), (0.03, 0.015, 1.27), 2.0)
        self.assertAlmostEqual(v, np.log1p(0.02 * 0.01 / 0.085) / 0.02)
        with self.assertRaises(ValueError):
            estimate(1.29, (0.0, 0.12, 1.3), (0.03, 0.015, 1.3), 2.0)
