from queue_audit import partition, tick_delta, verify_samples
from queue_suite import folder
from review import BASE, rows
from guard_review import ident
from joint_guard import data
import unittest


class Stick(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.before = rows(BASE / "last_state" / "episodes.csv")
        cls.hold = rows(BASE / "last_hold.csv")
        cls.after = data(folder("quantum", "focus"))

    def test_causal_cases(self):
        q = verify_samples(self.before, self.hold, self.after)
        self.assertEqual(
            (len(q), sum(r["first_layer"] for r in q), sum(r["kept"] for r in q)),
            (48, 23, 9),
        )
        self.assertEqual(sum(r["improved"] for r in q if r["kept"]), 8)

    def test_one_tick_or_equal(self):
        model = {ident(r): r for r in self.after}
        summary = tick_delta(self.before, [model[ident(r)] for r in self.before])
        self.assertEqual(summary["held"], 9)
        with self.assertRaises((ValueError, AssertionError)):
            tick_delta(
                self.before,
                [dict(r, active_s=float(r["active_s"]) + 0.04) for r in self.hold],
            )
        with self.assertRaises((ValueError, AssertionError)):
            tick_delta(self.before, [dict(r, final_mit="x") for r in self.before])

    def test_counts_and_conflicts(self):
        a = self.after
        u, overlap = partition({"one": a[:18], "two": a[14:20]})
        self.assertEqual(len(u), 20)
        self.assertEqual(overlap, {"one": 0, "two": 4})
        with self.assertRaises((ValueError, AssertionError)):
            partition({"one": a[:2], "two": [dict(a[0], error="0.0")]})
