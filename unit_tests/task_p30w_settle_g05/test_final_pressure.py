import unittest
from review import ROOT, BASE, rows
from final_pressure_review import compare_source, source, duplicates, episode
from support_memory import inputs


class StressIntegrity(unittest.TestCase):
    def test_old_rejection_cannot_be_treated_as_zero_or_as_observed(self):
        d = source(BASE / "guarded", "neighborhood", "SupportTurn")
        k = next(k for k, r in d.items() if r["status"] != "ok")
        old = d[k]
        a = next(
            r
            for r in rows(ROOT / "anchored/neighborhood.csv")
            if r["n"] == old["n"] and r["pause"] == old["pause"]
        )
        r = {**a, "controller": "Centered"}
        self.assertFalse(compare_source(r, old))
        summary = episode(r, None, old, False)
        self.assertEqual(summary["guarded_error"], "")
        self.assertNotEqual(summary["guarded_status"], "ok")
        self.assertEqual(summary["sensed_status"], "")
        self.assertFalse(summary["unseen"])
        for name, value in [
            ("status", "ok"),
            ("status", "unknown"),
            ("accepted_sha", "x" * 64),
        ]:
            with self.subTest(name=name), self.assertRaises(ValueError):
                compare_source(r, {**old, name: value})

    def test_successful_predecessor_must_match(self):
        old = rows(BASE / "guarded/neighborhood.csv")[0]
        cur = {**old, "controller": "Centered"}
        self.assertTrue(compare_source(cur, old))
        for name, value in [
            ("n", "1777"),
            ("gain_sha", "1" * 64),
            ("quiet500", "0"),
            ("clips", "1"),
        ]:
            with self.subTest(name=name), self.assertRaises(ValueError):
                compare_source({**cur, name: value}, old)

    def test_overlap_comparison(self):
        a = source(BASE / "guarded", "neighborhood", "SupportTurn")
        b = source(BASE / "guarded", "nearby", "SupportTurn")
        self.assertEqual(duplicates(a, b), len(inputs("nearby")))
        k = next(iter(b))
        with self.assertRaises(ValueError):
            duplicates(a, {**b, k: {**b[k], "error": "0"}})
