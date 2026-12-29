import unittest
import numpy as np
from check_grid import warm
from joined import Joined
from scan_join import finish
from arc import Limited


def one_second(cls):
    w = warm(0.9, [-1.3] * 150 + [0.0], cls)
    rates = []
    w.contact_callback = lambda m, d: rates.append(d.qvel[5])
    stats = finish(w, np.r_[[1.3] * 50, np.zeros(75)], 50)
    return stats, max(abs(np.asarray(rates)))


class Arc(unittest.TestCase):
    def test_old(self):
        r, v = one_second(Joined)
        self.assertAlmostEqual(r["error"], -27.260261957567096)
        self.assertGreater(v, 1.3)

    def test_speed(self):
        r, v = one_second(Limited)
        self.assertLessEqual(v, 1.3)
        self.assertEqual((r["stopped"], r["clips"], r["wheel_limit"]), (1, 0, 0))


class Aim(unittest.TestCase):
    def test_reversal_angle(self):
        from arc import AimPlan
        from restart_map import yaw

        w = warm(0.9, [-1.3] * 150 + [0.0], Limited)
        plan = AimPlan(1.3)
        rates = []
        w.contact_callback = lambda m, d: rates.append(d.qvel[5])
        poses = [yaw(w.data)]
        for i in range(300):
            cmd = plan.next(w.gyro, w.down)
            if not cmd:
                break
            w.step([0.0, 0.0, cmd])
            poses.append(yaw(w.data))
        self.assertEqual(cmd, 0.0)
        for _ in range(75):
            w.step([0.0, 0.0, 0.0], "stand")
            poses.append(yaw(w.data))
        y = np.unwrap(poses)
        self.assertLess(abs(np.degrees(np.median(y[-26:-1]) - y[0] - 1.3)), 2)
        self.assertLessEqual(max(abs(np.asarray(rates))), 1.3)
        self.assertEqual(w.saturation.sum(), 0)


class Headroom(unittest.TestCase):
    def test_brake_wheel_reserve(self):
        from run_arc import simulate

        result = simulate((None, "angle", 0.9, -1.3, 150, 50))
        self.assertEqual(
            (result["clips"], result["wheel"], result["quiet500"]), (0, 0, 1)
        )
        self.assertLess(abs(result["error"]), 2)


class Reach(unittest.TestCase):
    def test_short_request_is_infeasible(self):
        from arc import envelope

        e = envelope(-1.2, 1.3, 50, 1.3)
        self.assertAlmostEqual(e["at_deadline"], 0.7)
        self.assertAlmostEqual(e["with_tail"], 0.856)
        self.assertAlmostEqual(e["stop_by_deadline"], 0.518)
        self.assertEqual((e["min_active"], e["min_incl_stop"]), (68, 81))

    def test_mirror(self):
        from arc import envelope

        self.assertEqual(envelope(1.2, -1.3, 50, 1.3), envelope(-1.2, 1.3, 50, 1.3))


class Guards(unittest.TestCase):
    def test_bad_imu_latches(self):
        from arc import AimPlan

        for gyro, down in (
            ([0.0, 0.0, 0.0], [0.0, 0.0, -2.0]),
            ([0.0, 1.0], [0, 0, -1]),
            ([0.0, 0.0, np.nan], [0.0, 0.0, -1.0]),
        ):
            p = AimPlan(-1.3)
            self.assertEqual(p.next(gyro, down), 0.0)
            self.assertEqual(p.status, "invalid")
            self.assertEqual(p.next([0.0, 0.0, 0.0], [0.0, 0.0, -1.0]), 0.0)

    def test_cancel_latches(self):
        from arc import AimPlan

        p = AimPlan(1.3)
        data = ([0.0, 0.0, 0.0], [0.0, 0.0, -1.0])
        self.assertGreater(p.next(*data), 0.0)
        self.assertEqual(p.next(*data, cancel=True), 0.0)
        self.assertEqual(p.status, "cancelled")
        self.assertEqual(p.next(*data), 0.0)

    def test_timeout(self):
        from arc import AimPlan

        p = AimPlan(-1.3)
        data = ([0.0, 0.0, 0.0], [0.0, 0.0, -1.0])
        for _ in range(p.timeout):
            self.assertLess(p.next(*data), 0.0)
        self.assertEqual(p.next(*data), 0.0)
        self.assertEqual(p.status, "timeout")

    def test_reject_bad_plan(self):
        from arc import AimPlan, envelope

        for v in (np.nan, np.inf, 0.0):
            with self.assertRaises(ValueError):
                AimPlan(v)
        for args in (
            (-1.2, 1.3, 0),
            (0.2, 1.0, 50),
            (-1.4, 1.3, 50),
            (-1.2, 1.3, 50, 1.4),
        ):
            with self.assertRaises(ValueError):
                envelope(*args)

    def test_cannot_stop_in_tick(self):
        from arc import envelope

        self.assertIsNone(envelope(-1.2, 1.3, 1)["stop_by_deadline"])


class Sweep(unittest.TestCase):
    def test_analytic_vs_tick(self):
        from arc import envelope

        for a in (-1.2, -0.7, -0.43, 0.0):
            for cap in (0.8, 1.3):
                for n in (1, 9, 12, 23, 48, 50, 68, 99):
                    v = a
                    s = 0.0
                    for _ in range(n):
                        v = min(cap, v + 0.1)
                        s += v * 0.02
                    d = envelope(a, 1.3, n, cap)
                    self.assertAlmostEqual(d["at_deadline"], s)
                    for _ in range(14):
                        v += max(-0.1, min(0.1, -v))
                        s += v * 0.02
                    self.assertAlmostEqual(d["with_tail"], s)
                    if -a <= 0.1 * n:
                        self.assertAlmostEqual(
                            d["stop_by_deadline"],
                            0.02
                            * sum(
                                min(cap, a + i * 0.1, (n - i) * 0.1)
                                for i in range(1, n + 1)
                            ),
                        )

    def test_waypoints_both_directions(self):
        from run_arc import simulate

        for r in (-1.3, 1.3):
            s = simulate((None, "both", 0.9, r, 150, 50))
            self.assertEqual(
                (s["clips"], s["wheel"], s["quiet500"], s["status"]),
                (0, 0, 1, "released"),
            )
            self.assertLessEqual(max(s["cycle_wz"], s["cycle_psi_dot"]), 1.3)
            self.assertLess(abs(s["error"]), 2.0)
            self.assertLess(abs(s["first_deg"] - s["first_request_deg"]), 2.0)
            self.assertGreater(s["active_s"], 1.0)

    def test_timed_does_not_extend(self):
        from run_arc import simulate

        s = simulate((None, "timed", 0.9, -1.3, 150, 50))
        self.assertEqual(
            (s["active_s"], s["release_deg"], s["status"]),
            (1.0, s["deadline_deg"], "deadline"),
        )
        self.assertGreater(abs(s["error"]), 27.26)

    def test_no_translation(self):
        w = warm(0.9, [], Limited)
        for cmd in ([0, 0, 1.31], [0.01, 0, 0.1], [0, 0, np.nan]):
            with self.assertRaises(ValueError):
                w.step(cmd)
