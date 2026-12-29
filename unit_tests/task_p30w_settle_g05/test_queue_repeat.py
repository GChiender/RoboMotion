import unittest
from joint_guard import data
from review import BASE
from queue_repeat import keys, reproduce, summarize_rows
from guard_review import ident
from test_sustained_release import TWO


class Extreme(unittest.TestCase):
    def test_result_consistency(self):
        a = data(BASE / "fading_focus")
        t = keys({"focus": a})
        self.assertTrue(0 < len(t) < 100)
        self.assertTrue(all(k in {ident(r) for r in a} for k in t))
        keep = next(r for r in a if r["r"] == "1.3")
        bad = dict(keep, extended_failed="1")
        self.assertIn("focus/failure", keys({"focus": [bad]})[ident(bad)])

    def test_reproduce(self):
        r = next(x for x in data(BASE / "fading_mirror") if ident(x) == TWO)
        d = reproduce((TWO, r, "test"))
        self.assertEqual(d["mit"], r["final_mit"])
        self.assertEqual(d["fields"], len(r))
        self.assertAlmostEqual(d["angle10"], float(r["late_error"]))
        self.assertIn("10", summarize_rows([d]))
