import unittest
from entry_compare import render, state, parser, load
from entry_proof import FIX


class PairReplay(unittest.TestCase):
    def test_rejected_branch(self):
        a = load("short-02073", "horizon")
        self.assertEqual(a["phase"], "screen")
        self.assertEqual(a["cause"], ["wheel"])
        self.assertFalse(a["candidate_passed"])
        self.assertTrue(a["original_passed"])
        self.assertIn("FR", render(a))
        self.assertEqual(a["moves"], [163, 1, 31])
        self.assertEqual(a["tracking_ticks"], [286, 287, 362])
        self.assertIn("仅仿真", render(a))
        self.assertTrue(a["matched"])
        self.assertEqual(state(a), 1)
        for k in ("hardware", "training", "deployable", "holdout_read"):
            self.assertIs(a[k], False)

    def test_unregistered_reference(self):
        for bad in (
            "../short-02073",
            "short-00000",
            "screen",
            "new-10000",
            "real-00001",
        ):
            with self.assertRaises(ValueError):
                load(bad, FIX)
        with self.assertRaises(ValueError):
            load("short-02073", "g05")

    def test_valid_commands(self):
        a = parser().parse_args(["--case", "short-02073", "--model", "ramp", "--json"])
        self.assertTrue(a.json)
        self.assertEqual(a.case, "short-02073")
