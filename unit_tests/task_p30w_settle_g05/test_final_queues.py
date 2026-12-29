from final_queues import (
    chronology,
    phases,
    compare_saved,
    rollup,
    verify_clock,
    recheck,
)
from joint_guard import data
from review import BASE, rows
from queue_totals import summarize
from guard_review import detail
import unittest


class FinalEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.focus = data(BASE / "sustained_focus")
        cls.mirror = data(BASE / "quantum_mirror")

    def test_same_inputs(self):
        a = rollup({"focus": self.focus})
        self.assertEqual(a[0]["count"], 352)
        self.assertEqual(sum(r["count"] for r in a if r["dimension"] == "queue"), 352)
        self.assertEqual(a[0]["fails"], 0)
        with self.assertRaises(ValueError):
            rollup({"focus": [self.focus[0], self.focus[0]]})

    def test_no_evaluation_leak(self):
        with self.assertRaises(ValueError):
            phases({"dev": self.focus, "new": self.focus, "extra": self.mirror})
        x = phases(
            {"dev": self.focus[:5], "new": [self.focus[5]], "extra": [self.focus[6]]}
        )
        self.assertEqual(len(x["all"]), 7)

    def test_same_snapshot(self):
        compare_saved(
            BASE / "sample_clocks" / "camera_summary.csv",
            rows(BASE / "sample_clocks" / "camera_summary.csv"),
        )
        with self.assertRaises(ValueError):
            compare_saved(BASE / "sample_clocks" / "camera_summary.csv", [{}])
        self.assertEqual(verify_clock()["camera_frames"], 1152)

    def test_status(self):
        self.assertFalse(recheck()["allow_training"])
        with self.assertRaises(ValueError):
            chronology({"test": [self.focus[0]]}, ["oops"])
