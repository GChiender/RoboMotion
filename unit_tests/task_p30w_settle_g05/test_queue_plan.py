import unittest
from queue_plan import inputs, extra_tests, card, inspect, groups
from review import BASE, rows
from tempfile import TemporaryDirectory
from pathlib import Path
from queue_series import start
from guard_review import ident, detail
from joint_guard import data


class Grid(unittest.TestCase):
    def test_complete_pairing_and_independence(self):
        self.assertEqual(len(inputs("focus")), 352)
        self.assertEqual(len(inputs("short")), 2880)
        m = inputs("mirror")
        self.assertEqual(m, [(name, (-1, *k[1:])) for name, k in inputs("short")])
        self.assertTrue(set(m).isdisjoint(inputs("extra")))
        self.assertTrue(set(m).isdisjoint(inputs("new")))
        self.assertEqual(len(extra_tests()), 8)
        self.assertEqual(len(set(groups)), 7)
        for label in ("train", "real", "holdout"):
            with self.assertRaises(ValueError):
                inputs(label)

    def test_protocol_binding(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "p"
            z = card("focus", "outer")
            self.assertEqual(z["size"], 352)
            self.assertEqual(z["zero_duration_s"], 10)
            start(path, z, False)
            with self.assertRaises(ValueError):
                inspect(path, "focus", "inner")
            with self.assertRaises(ValueError):
                inspect(path, "focus", "outer")
