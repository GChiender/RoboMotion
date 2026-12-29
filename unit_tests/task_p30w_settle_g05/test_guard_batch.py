from tempfile import TemporaryDirectory
from pathlib import Path
import unittest
from guard_batch import schedule, reservation
from guard_review import extra


class SimOnly(unittest.TestCase):
    def test_budget_subset_and_isolation(self):
        a = schedule("dev")
        self.assertEqual(len(a), 10079)
        self.assertEqual(len(set(a)), len(a))
        self.assertTrue(all(label == "nominal" for label, _ in a))
        self.assertTrue({k for _, k in a}.isdisjoint(set(extra())))
        self.assertEqual(5120, len(schedule("extra")))
        with self.assertRaises(ValueError):
            schedule("train")

    def test_reservation(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "trial"
            self.assertEqual(reservation(path, "dev", "local", False), path)
            with self.assertRaises(FileExistsError):
                reservation(path, "dev", "local", False)
            self.assertEqual(reservation(path, "dev", "local", True), path)
            with self.assertRaises(ValueError):
                reservation(path, "extra", "local", True)
            with self.assertRaises(ValueError):
                reservation(path, "dev", "solo", True)
