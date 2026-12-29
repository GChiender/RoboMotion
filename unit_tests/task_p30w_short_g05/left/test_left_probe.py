"""Check matched profiles and left-origin held-out source labels."""

import unittest
from pathlib import Path

from fixed_cases import HERE, rows, schedule, warm
from scan_join import finish
from left.left_probe import Left

BASE = Path(__file__).resolve().parent
CANDIDATE = "clock/recover+hold"


def key(r):
    return tuple(r[k] for k in ("shape", "w", "mu", "n", "pause", "sign", "m"))


class LeftCases(unittest.TestCase):
    def test_copy_against_source(self):
        old = [
            r
            for f in ("short", "edges")
            for r in rows(HERE / "forecast" / (f + ".csv"))
            if float(r["w"]) > 0
        ]
        self.assertEqual(len(old), 60 + 96)
        src = {key(r): r for r in old}
        data = rows(BASE / "edges.csv")
        for label in ("base", CANDIDATE, "reset/recover+hold"):
            table = [r for r in data if r["branch"] == label]
            self.assertEqual(sorted(map(key, table)), sorted(map(key, old)))
            for r in table:
                if label == "base" or r["active"] == "0":
                    for k, v in src[key(r)].items():
                        if k != "branch":
                            self.assertEqual(v, r[k], k)

    def test_two_causal_replays(self):
        for pause, sign in [(12, 1), (24, -1)]:
            before, after, stand = schedule("step", 1.3, 150, pause, sign, 150)
            w = warm("forecast", 0.9, [])
            c = Left(CANDIDATE)
            for k, v in vars(w.controller).items():
                setattr(c, k, v)
            w.controller = c
            for v in before:
                w.step((0.0, 0.0, v))
            res = finish(w, after, stand)
            self.assertEqual(
                (res["stopped"], res["clips"], res["wheel_limit"]), (1, 0, 0)
            )
            self.assertEqual(c.count, 1)
            self.assertLess(abs(res["error"]), 5.0)

    def test_full_subset_all_finished_without_clipping(self):
        subset = [r for r in rows(BASE / "edges.csv") if r["branch"] == CANDIDATE]
        self.assertEqual(len(subset), 156)
        self.assertEqual(sum(int(r["active"]) for r in subset), 10)
        for r in subset:
            self.assertEqual(
                (r["stopped"], r["clips"], r["wheel_limit"]), ("1", "0", "0")
            )
            self.assertEqual(float(r["ref_change_deg"]), 0.0)

    def test_matched_friction_reruns(self):
        items = rows(BASE / "stress.csv")
        for mu in ("0.9", "0.7", "0.5"):
            original = [r for r in items if r["branch"] == "base" and r["mu"] == mu]
            subset = [r for r in items if r["branch"] == CANDIDATE and r["mu"] == mu]
            self.assertEqual(len(subset), 10)
            self.assertEqual(set(map(key, subset)), set(map(key, original)))
            for r in subset:
                self.assertEqual(
                    (r["stopped"], r["clips"], r["pre"], r["wheel_limit"]),
                    ("1", "0", "0", "0"),
                )
                self.assertEqual(float(r["ref_change_deg"]), 0.0)
            for k in (
                "error",
                "tilt_deg",
                "rl_peak480_n",
                "rl_peak20mean480_n",
                "rl_peak_full_n",
            ):
                self.assertLess(
                    max(abs(float(r[k])) for r in subset),
                    max(abs(float(r[k])) for r in original),
                )
