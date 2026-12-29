import unittest
from solver_turn import select_jobs, details, original, row_summary
from entry_extremes import directory
from review import load_trace


class ResolutionPairs(unittest.TestCase):
    def test_distinct_pairs_only(self):
        candidates = select_jobs({"screen"})
        self.assertEqual(len(candidates), 12)
        self.assertEqual(
            {x[:2] for x in candidates},
            {("short-02073", v) for v in ("fading", "horizon", "entry_room")},
        )
        for arg in [set(), {"new"}, {"development", "extra"}]:
            with self.assertRaises(ValueError):
                select_jobs(arg)

    def test_witness_from_untouched_screen(self):
        k = ("short-02073", "horizon", 1)
        source = original(*k[:2])
        trace = load_trace(directory("screen") / "horizon_short-02073.npz")
        n = 40 * (len(trace["request"]) + 65)
        rec = details(
            k, source, trace, dict(calls=n, inner=n, worlds=1, min_solref=0.002)
        )
        self.assertEqual(rec["reason"], "wheel")
        self.assertEqual(rec["outside"], 1)
        with self.assertRaises(ValueError):
            details(
                k, source, trace, dict(calls=n, inner=n + 1, worlds=1, min_solref=0.002)
            )
        with self.assertRaises(ValueError):
            details(
                k,
                dict(source, late_error="0"),
                trace,
                dict(calls=n, inner=n, worlds=1, min_solref=0.002),
            )

    def test_keep_mixed_outcomes(self):
        v = [
            dict(
                factor=f,
                case="short-02073",
                version="horizon",
                late_error=a,
                off=600,
                outside=int(a > 2),
                angle_fail=int(a > 2),
            )
            for f, a in zip((1, 2, 4, 8), (2.02, 1.99, 2.01, 1.96), strict=True)
        ]
        r = row_summary(v)
        self.assertEqual(r["fails"], 2)
        self.assertEqual(r["class_changed"], 1)
        self.assertAlmostEqual(r["range_deg"], 0.06)
        for a in [v[:3], v[::-1], v[:3] + [dict(v[3], version="other")]]:
            with self.assertRaises(ValueError):
                row_summary(a)

    def test_clock_gap_keeps_a_subsample_excursion(self):
        import numpy as np
        from solver_turn import speed_observation

        b = np.zeros((203 * 40, 10))
        b[:, 6] = 1.0
        b[82:86, 5] = 1.305
        p = np.zeros((12, 6))
        z = {"body": b, "off": 3, "start": 2, "packet": p, "gyro": np.zeros((4, 3))}
        r = {"cycle_over_ms": "2", "cycle_psi_ms": "2"}
        v = speed_observation(z, r)
        self.assertEqual(v["active_z_ms"], 2.0)
        self.assertEqual(v["peak_restart_ms"], 1.5)
        self.assertEqual(v["peak_200hz"], 0.0)
        self.assertEqual(v["peak_50hz"], 0.0)
        p[3, 2] = 1.305
        with self.assertRaises(ValueError):
            speed_observation(z, r)
