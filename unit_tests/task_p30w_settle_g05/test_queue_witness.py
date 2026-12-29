from queue_witness import checks, CASES, compare
from review import load_trace, BASE, rows
from guard_review import ident, detail
from joint_guard import data
from driver_witness import CRITICAL
from pair_rule import run
from stand_guard import row
import unittest


class DirectEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        j = ("clock", "all_4ms", CRITICAL)
        cls.d, p, info = run(j)
        cls.r = {k: str(v) for k, v in row(j, cls.d, p, info).items()}

    def test_all_fields_are_recoverable(self):
        s = checks(self.d, self.r)
        self.assertLess(s["peak_heading"], 1.3)
        with self.assertRaises(ValueError):
            checks(self.d, dict(self.r, error="0"))
        with self.assertRaises(ValueError):
            checks(self.d, dict(self.r, initial_mit="0" * 64))
        with self.assertRaises(ValueError):
            checks(self.d, dict(self.r, late_last_ms="0"))

    def test_rejection_of_timing_change(self):
        for label in ["gyro", "normal", "mit", "request", "packet"]:
            d = {**self.d, label: self.d[label].copy()}
            if label == "normal":
                d[label][14, 1] = -1
            elif label == "request":
                d[label][-50] = 1
            else:
                d[label].flat[6] += 0.01
            with self.subTest(label=label), self.assertRaises(ValueError):
                checks(d, self.r)
