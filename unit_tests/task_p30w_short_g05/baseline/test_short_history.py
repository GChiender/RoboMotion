"""Frozen forecast short-stop simulation evidence."""

from pathlib import Path
import unittest
from fixed_cases import rows
if __package__:
    from .short_history import sources, batch, verify, compare
else:
    from short_history import sources, batch, verify, compare

HERE = Path(__file__).resolve().parent


class ShortHistory(unittest.TestCase):
    def test_source_stays_immutable(self):
        data = sources()
        self.assertEqual(len(data), 136)
        item = data[0]
        with self.assertRaises(AssertionError):
            compare(item, dict(item, clips="wrong"))
        with self.assertRaises(AssertionError):
            compare(item, dict(item, error=""))

    def test_two_modes_reject_without_filling_missing_values(self):
        for shape, gap in (("step", "13"), ("smooth", "10")):
            old = next(
                r
                for r in sources()
                if r["shape"] == shape
                and r["pause"] == gap
                and r["outcome"] == "attitude_reject"
            )
            actual = batch([old])[0]
            self.assertEqual(actual["outcome"], "attitude_reject")
            self.assertIsNone(actual["error"])
            self.assertTrue(actual["first_clip_axis"])
            self.assertLess(actual["first_clip_ms"], actual["refusal_ms"])
            if shape == "step":
                self.assertEqual(actual["origin"], 0)
                self.assertTrue(0 < abs(actual["velocity_wz"]) < 1e-8)
                self.assertFalse(actual["restart_first"])
            else:
                self.assertEqual(actual["velocity_wz"], 0.0)
                self.assertGreater(actual["gyro_wz"], 0.0)
                self.assertTrue(actual["restart_first"])

    def test_archive(self):
        data = rows(HERE / "history.csv")
        verify(data)
        with self.assertRaises(AssertionError):
            verify(data[1:])
        with self.assertRaises(AssertionError):
            verify(data[:-1] + [data[0]])
