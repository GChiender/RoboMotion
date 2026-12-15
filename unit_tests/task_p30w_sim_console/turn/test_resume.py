import unittest
from p30w_console import export


class Resume(unittest.TestCase):
    def test_exact(self):
        saved = getattr(export, "manual_inputs", None)
        self.assertTrue(callable(saved))
        self.assertEqual(saved(self.rows), ("P75", [(0.25, 0, 0.5)]))

    def setUp(self):
        row = list(
            export.csv_rows(
                "P75",
                "clear",
                "manual",
                [[0] * 46] * 2,
                [[0, -1, 0, 0, 0, 0.25, 0, 0.5]],
                [[[0] * 6] * 16],
            )
        )
        self.rows = [list(map(str, r)) for r in row]

    def test_invalid(self):
        saved = getattr(export, "manual_inputs", None)
        self.assertTrue(callable(saved))
        for col, value in [
            (2, "auto"),
            (1, "low"),
            (4, "15"),
            (3, "-20"),
            (5, "0"),
            (9, "nan"),
            (9, "1.01"),
            (10, "0.25"),
            (11, "0.71"),
        ]:
            row = self.rows[1].copy()
            row[col] = value
            with self.assertRaises(ValueError):
                saved([self.rows[0], row])

    def test_blank(self):
        saved = getattr(export, "manual_inputs", None)
        self.assertTrue(callable(saved))
        for rows in [[], self.rows[:1], [["site"], ["P75"]], self.rows * 2]:
            with self.assertRaises(ValueError):
                saved(rows)
