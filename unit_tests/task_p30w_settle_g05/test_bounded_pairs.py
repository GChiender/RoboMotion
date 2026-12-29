import unittest
from bounded_pairs import plan, shape_key, project
from review import BASE, rows


class InputMatching(unittest.TestCase):
    def test_counts_and_missing(self):
        a, b = plan()
        self.assertEqual(len(a), 8431)
        self.assertEqual(len(b), 1255)
        self.assertEqual(sum(a[k]["shape"] == "smooth" for k in b), 135)

    def test_shape_and_area(self):
        old = rows(BASE / "centered/overview.csv")
        for q in old:
            k = shape_key(q)
            p = project(k, q)
            self.assertAlmostEqual(p[0], 0.02 * float(q["r"]) * int(q["n"]))
            self.assertAlmostEqual(p[1], 0.02 * float(q["r"]) * int(q["m"]))
            for label in ["cmd_sha", "accepted_sha"]:
                with self.assertRaises(ValueError):
                    project(k, dict(q, **{label: "0" * 64}))
            with self.assertRaises(ValueError):
                project(k, dict(q, pause="64"))
