from pair_rule import value, RULES, simulate
from rebound import SLOW
from review import BASE, rows
from guard_review import ident
import unittest


class Sensors(unittest.TestCase):
    def test_amplitude(self):
        for label in RULES:
            for a in [-5.0, -1.0, 0.0, 2.0, 7.0]:
                for b in [-3.0, -1.0, 0, 1.0, 9.0]:
                    v = value(a, b, label)
                    self.assertEqual(v, -value(-a, -b, label))
                    if a * b <= 0:
                        self.assertEqual(v, 0.0)
                    else:
                        self.assertGreater(v * b, 0)
                        self.assertLessEqual(abs(v), (abs(a) + abs(b)) / 2)
                        self.assertGreaterEqual(abs(v), min(abs(a), abs(b)))
            with self.assertRaises(ValueError):
                value(1, float("nan"), label)
        self.assertEqual(value(5, 1, "clock"), 2.0)
        self.assertEqual(value(-7, -1, "center"), -2.0)
        self.assertAlmostEqual(value(3, 1, "harmonic"), 1.5)
        self.assertEqual(value(1, 7, "one_side"), 4)

    def test_prefix(self):
        r = simulate(("clock", "all_4ms", SLOW))
        ref = next(
            x
            for x in rows(BASE / "rebound.csv")
            if ident(x) == ("all_4ms", SLOW) and x["version"] == "bound"
        )
        self.assertEqual(r["initial_mit"], ref["initial_mit"])
        self.assertEqual(r["packet_hash"], ref["packet_hash"])
