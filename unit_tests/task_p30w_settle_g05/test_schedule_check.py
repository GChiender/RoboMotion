import math
import unittest
from dataclasses import replace
from schedule_check import (
    positions,
    windows,
    validate_map,
    tokens,
    miniatures,
    inspect,
    replay,
    simulate,
)
from review import BASE, rows


class Schedule(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sources = rows(BASE / "preflight/mid.csv")
        cls.live = windows(cls.sources)
        cls.batch = miniatures(cls.live)

    def test_independent_binding(self):
        self.assertEqual(len(self.live), 200)
        self.assertEqual(sum(v.total for v in self.live), 118640)
        self.assertEqual(sum(len(tokens(v)) for v in self.live), 3600)
        self.assertEqual(len(set(t for v in self.live for t in tokens(v))), 3600)
        for f, v in [
            ("physical_steps", "1"),
            ("case", "88"),
            ("mu", "0.9"),
            ("raw_sha", "0" * 64),
            ("gap", "75"),
            ("active", "19"),
            ("rate", "-0.36001"),
            ("stop_ok", "0"),
            ("width", "270"),
        ]:
            with self.subTest(field=f), self.assertRaises(ValueError):
                windows([dict(self.sources[0], **{f: v})] + self.sources[1:])
        with self.assertRaises(ValueError):
            windows(self.sources[:-1])
        with self.assertRaises(ValueError):
            windows(self.sources + [self.sources[-1]])

    def test_epoch(self):
        report = validate_map(self.live, self.batch)
        self.assertEqual(report["slots"], 72)
        self.assertEqual(report["checkpoint"], 36)
        self.assertEqual(report["appearances"], 10800)
        self.assertEqual([r.slot for r in positions()], [r.slot for r in self.batch])
        a = self.batch[:]
        for pos in (0, 35, 71):
            for key, bad in [
                ("slot", 400),
                ("ids", a[(pos + 1) % 72].ids),
                ("ids", a[pos].ids[:-1]),
                ("epoch", -1),
                ("ids", (a[pos].ids[1],) + a[pos].ids[1:]),
                ("ids", ((a[pos].ids[0][0], 9999),) + a[pos].ids[1:]),
            ]:
                with self.subTest(slot=pos, field=key), self.assertRaises(ValueError):
                    validate_map(
                        self.live,
                        a[:pos] + [replace(a[pos], **{key: bad})] + a[pos + 1 :],
                    )
        with self.assertRaises(ValueError):
            validate_map(self.live, a[:-1])
        with self.assertRaises(ValueError):
            validate_map(self.live, a + a[-1:])

    def test_protection(self):
        self.assertEqual(replay()["stopped_before"], 48)
        self.assertEqual(simulate({})["validated_slots"], 72)
        s = simulate({("before", 36): math.nextafter(0.03, math.inf)})
        self.assertEqual(s["validated_slots"], 35)
        self.assertFalse(s["checkpoint"])
        self.assertFalse(simulate({("end", 36): float("nan")})["checkpoint"])
        self.assertTrue(simulate({("before", 37): 0.031})["checkpoint"])
        self.assertEqual(simulate({("end", 72): 0.031})["status"], "rejected")
        self.assertEqual(simulate({("before", 72): 0.03})["status"], "arithmetic_only")
        with self.assertRaises(ValueError):
            simulate({("end", 35): 0.01})

    def test_no_training_path(self):
        d, tab = inspect()
        self.assertEqual(d["blocked_faults"], 76)
        self.assertEqual(d["new_samples"], 0)
        self.assertEqual(d["updates"], 0)
        self.assertFalse(d["training"] or d["hardware"] or d["holdout"])
        self.assertEqual(len(tab["schedule_halts"]), 76)
        self.assertEqual(len(tab["schedule_blocks"]), 4)
