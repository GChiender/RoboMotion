import unittest
import numpy as np
from review import rows, ROOT
from route_probe import CASE, NEIGHBOR
from net_stop import StopRoute, simulate


class Terminal(unittest.TestCase):
    def test_all_targets_unchanged(self):
        values = rows(ROOT / "net_adjacent/results.csv")
        for k in (CASE, NEIGHBOR):
            expected = next(
                r
                for r in values
                if r["rule"] == "Stop"
                and float(r["mu"]) == k[1]
                and int(r["n"]) == k[3]
                and int(r["m"]) == k[5]
                and float(r["r"]) == k[2]
            )
            got = simulate(k)
            self.assertEqual(got["failed"], 0)
            self.assertEqual(
                {k: str(v) for k, v in got.items()},
                {k: v for k, v in expected.items() if k != "rule"},
            )

    def test_stop_and_rejection_no_motion(self):
        from heading_total import Braked

        a = StopRoute(1.3, 150, 2, 150, -1, Braked())
        o = np.array([0.0, 0.0, 0.0])
        g = np.array([0.0, 0.0, -1.0])
        self.assertEqual(a.next(0, o, g), 1.3)
        self.assertEqual(a.next(1, o, g, True), 0.0)
        self.assertEqual(a.next(2, o, g), 0.0)
        self.assertEqual(a.status, "cancelled")
