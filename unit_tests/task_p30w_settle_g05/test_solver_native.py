import unittest

from solver_native import schedule, source, score, ranges, digest, native, FACTORS
from review import BASE, load_trace


class ArchiveRefinement(unittest.TestCase):
    def test_board_only_and_separate(self):
        jobs = schedule()
        self.assertEqual(len(jobs), 240)
        self.assertEqual(sum(k[0] in ("D02", "D04", "D05") for k in jobs), 144)
        self.assertEqual({k[-1] for k in jobs}, {"board"})
        self.assertEqual(FACTORS, (1, 2, 4, 8))
        self.assertEqual(sum(len(FACTORS) for _ in jobs), 960)

    def test_old_window_and_identity(self):
        key = ("D02", 0.7, "nominal", 0, "board")
        d = load_trace(BASE / "mit_native" / native.filename(key))
        a, b, c = score(key, 1, d)
        self.assertEqual(a["factor"], 1)
        self.assertEqual(a["applied_sha"], source(key)["applied_sha"])
        self.assertEqual((len(b), len(c)), (5, 80))
        self.assertAlmostEqual(b[-1]["yaw_delta_deg"], -5.626, places=3)
        self.assertEqual(a["trace_sha"], digest(d))
        for k in ("u", "init", "pose"):
            other = d[k].copy()
            other.flat[0] += 0.0001
            with self.assertRaises(ValueError):
                score(key, 1, dict(d, **{k: other}))
        with self.assertRaises(ValueError):
            score(key, 4, dict(d, u=-d["u"]))
        with self.assertRaises(ValueError):
            score(key, 4, dict(d, init=-d["init"]))

    def test_pairing_drops_nothing(self):
        key = ("D05", 0.7, "nominal", 0, "board")
        d = load_trace(BASE / "mit_native" / native.filename(key))
        a = [score(key, f, d)[1][-1] for f in FACTORS]
        self.assertEqual(ranges(a)["yaw_range"], 0)
        for b in [
            a[:-1],
            a[::-1],
            a[:3] + [dict(a[3], actual_deg=0.0)],
            a[:3] + [dict(a[3], preroll_ms=200)],
        ]:
            with self.assertRaises(ValueError):
                ranges(b)
