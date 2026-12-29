import unittest
from fine_heading import transfer, record, score, INPUTS, compare
from guard_review import rows, BASE


class FixedStarts(unittest.TestCase):
    def test_sweep(self):
        self.assertEqual(len(set(INPUTS)), 48)
        with self.assertRaises(ValueError):
            record(("other", "nominal", 0.7, 60))

    def test_original_and_transfer(self):
        x = record(("original", "calf_late", 0.5, 60))
        ref = next(
            r
            for r in rows(BASE / "stand200/calf_late.csv")
            if r["mu"] == "0.5" and r["target"] == "60"
        )
        compare(x, ref)
        self.assertEqual(x["sha"], ref["sha"])
        self.assertFalse(x["within_one"])
        y = record(("transfer", "calf_late", 0.5, 60))
        self.assertTrue(y["within_two"])
        self.assertEqual(y["target"], 60)
        self.assertTrue(score(dict(y, late_deg=-2.01))["within_two"] == 0)
