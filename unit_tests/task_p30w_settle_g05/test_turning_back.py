from turning_back import Return, move, EXPERIMENTS, CASES, SIDE
from review import BASE, rows
from guard_review import detail
from joint_guard import data
import unittest


class PhaseTest(unittest.TestCase):
    def test_departure_returned(self):
        for label in EXPERIMENTS:
            a = Return(label)
            b = Return(label)
            for s in [
                0.0,
                0.1,
                0.2,
                0.4,
                0.2,
                -0.05,
                -0.1,
                -0.2,
                -0.4,
                -0.1,
                -0.1,
                0.0,
            ]:
                x, y = a.push(s), b.push(-s)
                self.assertAlmostEqual(x, -y)
                self.assertGreaterEqual(x * s, 0.0)
                if not s:
                    self.assertEqual(x, 0.0)
            with self.assertRaises(ValueError):
                a.push(float("inf"))
        a = Return("away")
        self.assertEqual(a.push(1), 1)
        self.assertEqual(a.push(1), 1)
        self.assertAlmostEqual(a.traveled, 0.02)
        self.assertEqual(a.push(-0.1), 0.0)
        self.assertEqual(a.push(-0.1), 0.0)

    def test_frozen_baseline(self):
        k = CASES[-1]
        q = move(("both", "all_late", k))
        self.assertAlmostEqual(q["late_error"], 2.1269, 3)
        a = detail(data(BASE / "bound_short"))["all_late", k]
        self.assertEqual(a["packet_hash"], q["packet_hash"])
        self.assertEqual(a["initial_mit"], q["initial_mit"])
