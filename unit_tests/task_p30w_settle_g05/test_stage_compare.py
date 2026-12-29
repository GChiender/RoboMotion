import unittest
from stage_compare import (
    comparison,
    verify_references,
    make_rows,
    stage_summary,
    check_extra,
)
from review import BASE, rows
from guard_review import detail
from joint_guard import data
from audit_transients import original


class Paired(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a = original()
        cls.b = detail(data(BASE / "bound_focus"))
        cls.left = [cls.a[k] for k in cls.b.keys() & cls.a.keys()]
        cls.right = [cls.b[k] for k in cls.b.keys() & cls.a.keys()]

    def test_match_before_changes(self):
        r = comparison("sample", self.left, self.right)
        self.assertEqual(r["count"], 112)
        self.assertEqual(r["prefix_equal"], 112)
        self.assertLess(r["request_equal"], 112)
        with self.assertRaises(ValueError):
            comparison("x", self.left, self.right[:-1])
        with self.assertRaises(ValueError):
            comparison("x", self.left, [dict(x, target_deg="12") for x in self.right])
        with self.assertRaises(ValueError):
            comparison("x", self.left, [dict(x, prior_sha="bad") for x in self.right])

    def test_stage_errors(self):
        s, e = stage_summary("bound", "focus", list(self.b.values()))
        self.assertEqual((s["count"], s["failed"], s["extended_failed"]), (344, 0, 1))
        self.assertEqual(len(e), 1)
        self.assertEqual(e[0]["violations"], "late_error")
        a, b = stage_summary("local", "short", data(BASE / "local_short"))
        self.assertEqual((a["count"], a["failed"], len(b)), (2880, 1, 1))
        self.assertEqual(a["extended_failed"], "")
        self.assertEqual(b[0]["violations"], "short_quiet")

    def test_disjoint_motion_keys_not_just_queue(self):
        with self.assertRaises(ValueError):
            check_extra(self.left, self.right)
        self.assertTrue(check_extra(self.left, [dict(self.left[0], mu="0.554")]))
