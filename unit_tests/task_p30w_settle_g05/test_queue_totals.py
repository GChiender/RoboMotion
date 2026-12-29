from queue_totals import classify, summarize, quantized, checks
import unittest
from joint_guard import data
from review import BASE
from queue_plan import extra_tests
from guard_review import detail, ident


class Summary(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a = data(BASE / "sustained_focus")
        cls.b = data(BASE / "quantum_mirror")

    def test_observations(self):
        c = summarize("focus", self.a)
        self.assertEqual(c["count"], 352)
        self.assertEqual(c["fails"], 0)
        self.assertGreater(c["pass1"], 0)
        self.assertGreater(c["pass1"], c["pass05"])
        self.assertEqual(c["pass2"], len(self.a))
        self.assertEqual(sum(classify(r)["fail"] for r in self.b), 3)
        self.assertTrue(all(classify(r)["yaw_peak"] <= 1.3 for r in self.a))

    def test_reject_scoring_and_provenance_changes(self):
        for k, v in (
            ("late_error", 4),
            ("target_deg", 2),
            ("cycle_wz", 1.32),
            ("first_goal", 0),
            ("frames", 120),
            ("packet_hash", "oops"),
            ("late_last_ms", 1300),
        ):
            with self.subTest(k=k), self.assertRaises(ValueError):
                checks(dict(self.a[0], **{k: v}))

    def test_summary_failures(self):
        a = quantized("mirror")
        self.assertEqual(len(a), 2880)
        self.assertEqual(sum(int(r["extended_failed"]) for r in a), 3)
        with self.assertRaises(ValueError):
            quantized("invalid")
