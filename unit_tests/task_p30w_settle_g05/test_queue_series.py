import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from queue_series import recipe, start, check_chunks, inspect_group
from stand_batch import stage_keys
from pair_rule import simulate
from review import rows
from measure import tl
from rebound import SLOW


class Reproducible(unittest.TestCase):
    def test_identity_and_plan(self):
        for name in ["robot", "ppo", "change_duration"]:
            with self.assertRaises(ValueError):
                recipe("focus", name)
        with self.assertRaises(ValueError):
            recipe("train", "clock")
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "series"
            config = recipe("focus", "clock")
            start(path, config, False)
            start(path, config, True)
            with self.assertRaises(ValueError):
                start(path, {**config, "version": "harmonic"}, True)
            with self.assertRaises(FileExistsError):
                start(path, config, False)
            with self.assertRaises(ValueError):
                check_chunks(path, stage_keys("focus"), "clock")

    def test_resume_refuses_tampered_or_mismatched_groups(self):
        a = simulate(("clock", "all_4ms", SLOW))
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            f = path / "data_000000.csv"
            tl.table(f, [a])
            keys = [("all_4ms", SLOW)]
            x = check_chunks(path, keys, "clock")
            self.assertEqual(len(x), 1)
            for bad in [[("nominal", SLOW)], keys + keys]:
                with self.assertRaises(ValueError):
                    check_chunks(path, bad, "clock")
            with self.assertRaises(ValueError):
                check_chunks(path, keys, "harmonic")
            (path / "data_000000.part").touch()
            with self.assertRaises(ValueError):
                check_chunks(path, keys, "clock")
