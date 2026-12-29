import unittest
import copy
from signals import reference, recording, summarize


class Validation(unittest.TestCase):
    def test_D1_each_window(self):
        from gate import qualify

        d = recording("first")
        old = summarize(d, reference("first"))
        new = copy.deepcopy(old)
        for row in new["windows"]:
            for key in ("wheel", "wheel_mae_mean", "hz_diff", "leg"):
                row[key] *= 0.5
            row["phase"]["relative_deg"] *= 0.5
        self.assertEqual(qualify(old, new), [])
        new["windows"][1]["phase"]["relative_deg"] = 99.0
        self.assertTrue(qualify(old, new))
        new["windows"][1]["phase"]["relative_deg"] = float("nan")
        self.assertTrue(qualify(old, new))

    def test_D2_limits(self):
        from gate import healthy

        x = {"clips": 0, "end_speed": 0.012, "end_rate": 0.04}
        self.assertTrue(healthy(x))
        for key, y in [
            ("clips", 1),
            ("end_rate", 0.06),
            ("end_speed", 0.03),
            ("end_speed", float("nan")),
        ]:
            self.assertFalse(healthy({**x, key: y}))

    def test_D3_distinguish_held_out(self):
        from gate import flat_cases

        rows = flat_cases()
        self.assertEqual(len(rows), 62)
        self.assertEqual(len(set(row[0] for row in rows)), 62)
        self.assertEqual(sum(sec == 5 and cmd[2] != 0 for k, cmd, sec in rows), 40)
