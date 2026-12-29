import unittest
import numpy as np
from full_imu import FineRoute, simulate, LONG, CHECKS
from heading_total import Braked
from net_stop import simulate as coarse


class RouteIMU(unittest.TestCase):
    def setUp(self):
        self.g = np.array([0.0, 0.0, -1.0])
        self.v = np.array([0.0, 0.0, 0.3])
        self.plan = FineRoute(1.3, 150, 1, 50, -1, Braked())

    def test_missing_cancel_and_stale_latch(self):
        p = self.plan
        self.assertEqual(p.next(0, self.v, self.g), 1.3)
        self.assertEqual(p.next(1, self.v, self.g), 0)
        self.assertEqual(p.status, "invalid")
        self.assertEqual(p.next(2, self.v, self.g), 0)
        for faults, reason in [
            ([0, 10, 10], "invalid"),
            ([0, 10, 20, 30], "cancelled"),
        ]:
            p = FineRoute(1.3, 150, 1, 50, -1, Braked())
            p.next(0, self.v, self.g)
            for t in faults:
                p.sample(t, self.v, self.g)
            self.assertEqual(p.next(1, self.v, self.g, len(faults) == 4), 0)
            self.assertEqual(p.status, reason)
            self.assertEqual(p.next(2, self.v, self.g), 0)

    def test_pulse_during_first_and_second(self):
        p = FineRoute(1.3, 5, 1, 20, -1, Braked())
        p.controller.hip_forecast = 0
        p.next(0, self.v, self.g)
        for i in range(1, 26):
            for j in (0, 10, 20, 30):
                p.sample((i - 1) * 40 + j, self.v if j != 10 else self.v * 2, self.g)
            p.next(i, self.v, self.g)
            self.assertAlmostEqual(p.integrated, i * 0.0075)
            if p.plan is not None:
                self.assertAlmostEqual(p.sensed + p.plan.angle, p.integrated)
        self.assertIsNotNone(p.plan)
        self.assertEqual(p.start, p.waypoint + 1)

    def test_original_counterexample(self):
        self.assertEqual(len(set(CHECKS)), 12)
        self.assertGreater(coarse(LONG)["error"], 2)
        x = simulate(LONG)
        self.assertEqual(x["failed"], 0, x)
        self.assertLess(abs(x["error"]), 2)
        self.assertEqual(
            x["frames"], 4 * round((x["first_s"] + x["active_s"]) / 0.02 + LONG[4])
        )
