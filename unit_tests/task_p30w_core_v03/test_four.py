import unittest
import numpy as np


class Replay(unittest.TestCase):
    def test_past_only(self):
        from four import data, prepare

        d = data()
        steps, initial = prepare(d)
        self.assertEqual(len(steps), 2383)
        self.assertTrue(all(s[1] == "walk" for s in steps))
        self.assertEqual(set(initial), {"q", "dq", "omega", "quat"})
        for k in ("target", "imu", "state"):
            self.assertTrue(d[k].dtype.kind == "f")
            d[k][1:] = 12345.0
        a, b = prepare(d)
        np.testing.assert_array_equal(
            np.array([r[2] for r in steps]), np.array([r[2] for r in a])
        )
        for k in initial:
            np.testing.assert_array_equal(initial[k], b[k])

    def test_changing_model(self):
        from four import compare_log, load_log

        a = load_log("v037")
        self.assertTrue(compare_log(a, "v037"))
        self.assertFalse(compare_log(a, "v035"))
        a["mit"][900, 4, 0] += 0.01
        self.assertFalse(compare_log(a, "v037"))
        with self.assertRaises(ValueError):
            load_log("missing")
