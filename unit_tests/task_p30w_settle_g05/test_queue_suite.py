import unittest
from queue_suite import step, identity, setup, summarize, compare_run
from queue_plan import card
from turning_back import CASES
from review import BASE, rows
from guard_review import ident


class Window(unittest.TestCase):
    def test_safety(self):
        for label in ["real", "ppo", "approve", "external"]:
            with self.assertRaises(ValueError):
                setup(label)
        self.assertEqual(identity("outer", "focus")["version"], "outer")

    def test_after_zero_only(self):
        job = "outer", "all_late", CASES[-1]
        r = step(job)
        ref = next(
            a
            for a in rows(BASE / "turning_back.csv")
            if a["version"] == job[0] and ident(a) == job[1:]
        )
        compare_run({f: str(v) for f, v in r.items()}, ref)
        with self.assertRaises(ValueError):
            compare_run(
                {**{f: str(v) for f, v in r.items()}, "initial_mit": "1" * 64}, ref
            )
