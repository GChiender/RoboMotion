from sustained_suite import activate, FILES, NAME
import queue_suite as run
from test_sustained_release import TWO
from turning_back import CASES
import unittest


class Scope(unittest.TestCase):
    def test_no_changed_registration(self):
        original = run.METHODS
        with activate():
            self.assertEqual(run.METHODS, (NAME,))
            with self.assertRaises(ValueError):
                run.setup("train")
            self.assertEqual(run.FILES, FILES)
        self.assertEqual(run.METHODS, original)

    def test_registered_jobs(self):
        with activate():
            for job, used in [(TWO, 0), (("all_late", CASES[-1]), 1)]:
                r = run.step((NAME, *job))
                self.assertEqual((r["proposed_tick"], r["held_tick"]), (1, used))
                self.assertFalse(r["extended_failed"])

    def test_midpath_limit(self):
        with activate():
            r = run.step((NAME, "all_4ms", (-1, 0.7, 1.3, 163, 1, 50)))
            self.assertFalse(r["extended_failed"])
            self.assertGreater(r["interior_steps"], 0)
            self.assertLessEqual(r["cycle_wz"], 1.3)
            self.assertLessEqual(r["cycle_psi_dot"], 1.3)
