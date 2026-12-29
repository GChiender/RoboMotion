import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from stand_batch import create, coverage, catalog, validate, stage_keys
from stand_guard import simulate
from rebound import SLOW
from review import BASE, rows


class Protected(unittest.TestCase):
    def test_locked_inputs_and_program(self):
        with TemporaryDirectory() as tmp:
            d = Path(tmp) / "set"
            create(d, "focus", "bound", False)
            create(d, "focus", "bound", True)
            with self.assertRaises(ValueError):
                create(d, "dev", "bound", True)
            with self.assertRaises(FileExistsError):
                create(d, "focus", "bound", False)
            with self.assertRaises(ValueError):
                catalog("dev", "hardware")
            with self.assertRaises(ValueError):
                catalog("train", "bound")
            self.assertIn(("all_4ms", SLOW), stage_keys("focus"))
            self.assertEqual(len(stage_keys("focus")), 344)

    def test_no_partial_or_unscored_runs(self):
        a = simulate(("bound", "all_4ms", SLOW))
        r = {k: str(v) for k, v in a.items()}
        keys = [("all_4ms", SLOW)]
        validate([r], keys, "bound")
        with self.assertRaises(ValueError):
            validate([r, r], keys, "bound")
        with self.assertRaises(ValueError):
            validate([r], [("nominal", SLOW)], "bound")
        with self.assertRaises(ValueError):
            validate([dict(r, extended_failed="1")], keys, "bound")
