"""G03 guards. No fresh experience, optimizer state or weight updates."""

import json
import tempfile
import unittest
from pathlib import Path
import torch
from group03 import experiment as e
from group02 import run as previous


class Group03(unittest.TestCase):
    def test_B1_raw_kl(self):
        a = torch.zeros((2, 16), dtype=torch.float64)
        b = a.clone()
        b[0] = 0.2
        self.assertAlmostEqual(e.analytic_kl(a, b), 4.0)
        self.assertEqual(e.analytic_kl(a, a), 0.0)
        with self.assertRaises(ValueError):
            e.analytic_kl(a, b[:1])

    def test_B2_lr_persists_across_rounds(self):
        rate = 0.0003
        for k, expected in (
            (0.02, 0.0003),
            (0.02001, 0.0002),
            (0.005, 0.0002),
            (0.0, 0.0002),
            (0.0001, 0.0003),
        ):
            rate = e.decision(rate, k, 0.03, 1.0)
            self.assertAlmostEqual(rate, expected)
        self.assertEqual(e.decision(0.0003, 0.021, 0.029, 5.0, full=True), 0.0003)
        self.assertAlmostEqual(e.decision(0.00001, 0.04, 0.029, 1.0), 0.00001)

    def test_B3_reject_first(self):
        for k, approx, loss in [
            (0.0001, 0.03300962597131729, 49.04044723510742),
            (0.021, 0.0300001, 3.0),
            (0.01, float("nan"), 0.0),
            (float("inf"), 0.01, 4.0),
            (0.009, 0.01, float("nan")),
        ]:
            for full in [False, True]:
                with self.assertRaises(FloatingPointError):
                    e.decision(0.0003, k, approx, loss, full=full)

    def test_B4_schedule_and_limits(self):
        for i in range(4):
            rows = e.schedule(i, 900 * i, 18 * i, i)
            self.assertEqual(rows, previous.commands(i))
            self.assertTrue(set(rows).isdisjoint(previous.RESERVED))
        for args in [
            (4, 3600, 72, 4),
            (1, 900, 17, 1),
            (2, 1800, 36, 1),
            (3, 2701, 54, 3),
        ]:
            with self.assertRaises(ValueError):
                e.schedule(*args)

    def test_B5_primary_step_not_last(self):
        self.assertTrue(e.main_checkpoint(2, 36, "candidate-1.pt"))
        self.assertTrue(e.main_checkpoint(4, 36, "candidate-1.pt"))
        for args in [
            (1, 36, "candidate-1.pt"),
            (2, 36, "halted.pt"),
            (3, 54, "candidate-2.pt"),
        ]:
            self.assertFalse(e.main_checkpoint(*args))

    def test_B6_exclusive(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            e.claim(root, dict(id="initial"))
            with self.assertRaises(FileExistsError):
                e.claim(root, dict(id="retry"))
            self.assertEqual(
                json.loads((root / "start.json").read_text())["id"], "initial"
            )
