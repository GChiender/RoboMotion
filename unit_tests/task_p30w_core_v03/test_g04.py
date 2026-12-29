import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
import torch
from core_v01.world import World
from core_v02.residual import Residual
from core_v03.continuous import Controller
from test_control03 import roll


class PolicyTest(unittest.TestCase):
    def test_single_difference_and_isolation(self):
        from g04 import experiment as x

        engine = x.private_engine()
        self.assertIs(x.g2.p.Residual, Residual)
        self.assertIs(engine.Residual, x.Residual31)
        self.assertIsNot(engine, x.g2.p)
        self.assertEqual(x.original.ROOT, x.OLD)
        self.assertNotEqual(x.SNAP, x.original.SNAP)
        self.assertEqual(x.template.STEPS, x.ROOT / "steps")
        self.assertEqual(engine.SEED, 17)
        self.assertEqual(engine.COMMANDS, x.g2.p.COMMANDS)
        self.assertTrue(issubclass(engine.Residual, Controller))

    def test_zero_and_single_request(self):
        from g04.experiment import Residual31

        marked = Residual31(World().joint_range, enabled=True)
        reference = Controller()
        cmd = (0.0, 0.0, -0.36)
        np.testing.assert_array_equal(roll(marked, cmd, 80), roll(reference, cmd, 80))
        marked.request(np.ones(16))
        trial = roll(marked, cmd, 1)
        base = roll(reference, cmd, 1)
        self.assertGreater(np.max(abs(trial - base)), 0)
        np.testing.assert_array_equal(trial[:, :, 2:], base[:, :, 2:])
        np.testing.assert_array_equal(roll(marked, cmd, 1), roll(reference, cmd, 1))

    def test_schedule_and_stops(self):
        from g04 import experiment as x

        for n in range(4):
            commands = x.template.schedule(n, n * 900, n * 18, n)
            self.assertEqual(len(commands), 6)
            self.assertTrue(set(commands).isdisjoint(x.g2.RESERVED))
        for args in (
            (4, 3600, 72, 4),
            (1, 899, 18, 1),
            (2, 1800, 35, 2),
            (2, 1800, 36, 1),
        ):
            with self.assertRaises(ValueError):
                x.template.schedule(*args)
        for val in [0.030001, float("nan"), float("inf")]:
            with self.assertRaises(FloatingPointError):
                x.template.decision(0.0003, 0.024, val, 0.0)
        self.assertAlmostEqual(x.template.decision(0.0003, 0.024, 0.03, 0.0), 0.0002)
        self.assertAlmostEqual(
            x.template.decision(0.0003, 0.024, 0.03, 0.0, full=True), 0.0003
        )

    def test_training_claim_exclusive(self):
        from g04 import experiment as x

        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            x.template.claim(path, {"id": "test"})
            with self.assertRaises(FileExistsError):
                x.template.claim(path, {"id": "second"})
        for k in [0, 1, 2, 3, 4]:
            self.assertEqual(
                x.template.main_checkpoint(k, 36, "candidate-1.pt"), k >= 2
            )
            self.assertFalse(x.template.main_checkpoint(k, 35, "candidate-1.pt"))
            self.assertFalse(x.template.main_checkpoint(k, 36, "halted.pt"))

    def test_older_recording_is_not_a_batch(self):
        from g04 import experiment as x

        with self.assertRaises(ValueError):
            x.private_engine()._samples(dict(sampled=torch.tensor([False])))

    def test_unchanged_nonspins_and_inputs(self):
        from g04 import experiment as x

        base = x.g2.read(x.original.SNAP / "baseline.pt")["data"]
        with self.assertRaises(ValueError):
            x.first_match(base, base, True)
        sample = {**base, "mit": base["mit"].clone()}
        sample["mit"][:2, 0, 1, 0] += 0.001
        x.first_match(sample, base, True)
        sample["mit"][2, 0, 1, 0] += 0.01
        with self.assertRaises(ValueError):
            x.first_match(sample, base, True)
        bad = {**base, "delay_steps": base["delay_steps"] + 1}
        with self.assertRaises(ValueError):
            x.first_match(bad, base, False)

    def test_original_failure_and_prereqs(self):
        from g04 import experiment as x

        m = x.required()
        self.assertEqual(m["engine"]["seed"], 17)
        self.assertTrue(m["engine"]["simulation_only"])
        self.assertEqual(m["analytic"], x.ANALYTIC_SHA)
        self.assertEqual(m["short"], x.SHORT_SHA)
