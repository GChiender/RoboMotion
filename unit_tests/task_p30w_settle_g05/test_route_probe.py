import unittest
import numpy as np
from review import load_trace, BASE
from route_probe import coverage, compare_origin, metrics, motion


class SafetyWindows(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = load_trace(BASE / "net_examples/-1_0.9_-1.3_150_1_50.npz")

    def test_all_signals_and_5ms(self):
        d = self.d
        t = int(d["off"])
        self.assertTrue(coverage(d, t, 200))
        for k in ("normal", "body", "mit", "gyro", "clips", "request"):
            with self.assertRaises(ValueError):
                coverage({**d, k: d[k][:-1]}, t, 200)
        for name in ("normal", "body", "gyro", "accepted", "mit"):
            bad = d[name].copy()
            bad[2] = np.inf
            with self.assertRaises(ValueError):
                coverage({**d, name: bad}, t, 200)

    def test_numeric_scale_and_slower_terminal_movement_are_checked(self):
        d = self.d
        z = metrics(d, int(d["off"]), 200, -1.3 * 0.02 * 100)
        self.assertEqual(z["quiet"], 1)
        self.assertAlmostEqual(z["error"], -0.195974850759, places=9)
        body = d["body"].copy()
        body[-1, 0] = 0.031
        self.assertEqual(
            metrics({**d, "body": body}, int(d["off"]), 200, -1.3 * 0.02 * 100)[
                "quiet"
            ],
            0,
        )
        with self.assertRaises(ValueError):
            metrics(d, int(d["off"]), 500, 0.0)

    def test_check_metadata_and_prefix(self):
        d = self.d
        compare_origin(d, d)
        for key in (
            "normal",
            "gyro",
            "pre",
            "request",
            "reference",
            "body",
            "pos",
            "yaw",
            "accepted",
            "clips",
            "mit",
            "down",
        ):
            new = d[key].copy()
            new[0] += 1
            with self.subTest(key=key), self.assertRaises(ValueError):
                compare_origin({**d, key: new}, d)
        new = d["mit"].copy()
        new[int(d["start"])] += 1
        compare_origin({**d, "mit": new}, d)
