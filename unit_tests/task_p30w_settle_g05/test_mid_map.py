from copy import deepcopy
import unittest
from mid_map import records, verify, replay, inputs
from delay_check import CONDITIONS


class Map(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pool = records()

    def test_dimensions(self):
        q = self.pool
        self.assertEqual(len(q), 200)
        self.assertEqual(
            [sum(r["coverage"][i] > 0 for r in q) for i in range(3)], [64, 16, 9]
        )
        self.assertEqual(
            sum(abs(r["errors"][k][0]) > 2 for r in q for k in range(3)), 140
        )
        self.assertEqual(q[139]["gap"], 75)
        self.assertEqual(len(q[139]["errors"][0]), 8)
        self.assertEqual(sum(len(t) for r in q for t in r["errors"]), 4800)

    def test_grid_corruption(self):
        for change in ("duplicate", "nan", "counts", "missing_axis", "name"):
            r = deepcopy(self.pool)
            if change == "duplicate":
                r[-1] = r[0]
            if change == "nan":
                r[9]["errors"][0][0] = float("nan")
            if change == "counts":
                r[0]["coverage"] = [0, 2, 4]
            if change == "missing_axis":
                r[7]["peaks"][0].pop()
            if change == "name":
                r[10]["history"] = "<script>"
            with self.assertRaises(ValueError):
                verify(r)

    def test_replay(self):
        for n, mu, which in [(0, 0.7, CONDITIONS[0]), (139, 0.9, CONDITIONS[-1])]:
            r = replay(n, mu, which)
            self.assertTrue(r["matched"])
            self.assertEqual(r["case"], n)
            self.assertEqual(r["label"], which)
            self.assertFalse(r["training"])
            self.assertFalse(r["hardware"])
            self.assertFalse(r["holdout"])
        for val in (
            (200, 0.7, "nominal"),
            (-1, 0.5, "nominal"),
            (0, 0.6, "nominal"),
            (0, 0.9, "trial"),
            (True, 0.7, "nominal"),
        ):
            with self.assertRaises(ValueError):
                inputs(*val)
