import json
import tempfile
from pathlib import Path
import unittest
from group02 import run
from core_v02 import residual_ppo as p


class Group02Tests(unittest.TestCase):
    def test_A1_frozen_split(self):
        seen = set()
        for i, speed in enumerate((0.1, 0.3, 0.2, 0.4)):
            c = run.commands(i)
            self.assertEqual(
                c, p.COMMANDS[:4] + ((speed, 0.0, 0.36), (speed, 0.0, -0.36))
            )
            seen.update(c)
        self.assertEqual(len(seen), 12)
        self.assertTrue(seen.isdisjoint(run.RESERVED))
        self.assertEqual(len(set(run.RESERVED)), 8)
        for i in (-1, 4):
            with self.assertRaises(ValueError):
                run.commands(i)

    def test_A2_scoped_command_table(self):
        engine = run.private_engine()
        self.assertIsNotNone(engine)
        orig = p.COMMANDS
        with self.assertRaisesRegex(RuntimeError, "abort"):
            with run.command_scope(engine, run.commands(0)):
                self.assertEqual(engine.COMMANDS, run.commands(0))
                self.assertEqual(p.COMMANDS, orig)
                self.assertIs(engine._rollout.__globals__["COMMANDS"], engine.COMMANDS)
                raise RuntimeError("abort")
        self.assertEqual(engine.COMMANDS, orig)

    def test_A3_budget_and_phases(self):
        for prior in range(9):
            self.assertTrue(run.check_turn(prior, bool(prior % 2), 18 * (prior // 2)))
        for args in [
            (0, True, 0),
            (1, True, 1),
            (2, False, 17),
            (8, True, 72),
            (9, True, 72),
            (10, False, 90),
        ]:
            with self.assertRaises(ValueError):
                run.check_turn(*args)

    def test_A4_main_checkpoint(self):
        self.assertTrue(run.eligible(2, 36, False))
        self.assertTrue(run.eligible(4, 36, False))
        for args in [(1, 36, False), (2, 35, False), (3, 54, False), (2, 36, True)]:
            self.assertFalse(run.eligible(*args))

    def test_A5_no_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "start.json"
            run.write(f, {"first": 1})
            with self.assertRaises(FileExistsError):
                run.write(f, {"second": 1})
            self.assertEqual(json.loads(f.read_text()), {"first": 1})
