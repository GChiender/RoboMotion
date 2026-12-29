import unittest
import numpy as np
import representation as rep


class Representation(unittest.TestCase):
    def test_substitution_both_directions_and_exact_only(self):
        v = np.array([0.36, 0.3564, 0.0, -0.3564, -0.36])
        old = v.copy()
        up, down = (rep.encode(v, k) for k in ("above", "below"))
        self.assertGreater(up[0], v[0])
        self.assertLess(down[0], v[0])
        self.assertEqual(up[-1], -up[0])
        self.assertEqual(down[-1], -down[0])
        for a in (up, down):
            np.testing.assert_array_equal(a[1:-1], v[1:-1])
            np.testing.assert_array_equal(a.astype("f"), v.astype("f"))
        np.testing.assert_array_equal(old, v)
        with self.assertRaises(ValueError):
            rep.encode(v, "unplanned")

    def test_plateau_end_only(self):
        v, e, _ = rep.plan(next(rep.design.design()))
        for k in ("last_up", "last_down"):
            w = rep.encode(v, k, e)
            self.assertEqual(np.flatnonzero(w != v).tolist(), [e - 1])
            np.testing.assert_array_equal(v.astype("f"), w.astype("f"))
        with self.assertRaises(ValueError):
            rep.encode(v, "last_up", e + 1)

    def test_partial_state_holds_previous_observations(self):
        c = next(rep.design.design())
        rows = rep.case((0, c, 0.7))
        self.assertEqual(len(rows), 6)
        for m in rows:
            self.assertEqual(m["outcome"], "complete")
            self.assertEqual(m["active"], 18)
            self.assertEqual(m["same_float_commands"], 1)
            if m["encoding"].startswith("last"):
                self.assertEqual(m["common_last_observation"], 1)
