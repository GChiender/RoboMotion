import unittest
from review import rows, BASE, key
from net_review import ID
from fine_review import get, compare, audit_grid


class FineReports(unittest.TestCase):
    def test_defects_and_repeats(self):
        a, n = get(BASE / "fine_probe", "focus")
        self.assertEqual(n["count"], 12)
        where = next(iter(a))
        b = {**a, where: {**a[where], "error": "2.9", "failed": "1"}}
        result, rows = compare(b, a)
        self.assertEqual(result["before_failed"], 1)
        self.assertEqual(sum(int(x["before_failed"]) for x in rows), 1)
        with self.assertRaises(ValueError):
            compare(a, b)
        with self.assertRaises(ValueError):
            compare(a, dict(list(a.items())[1:]))
        with self.assertRaises(ValueError):
            compare(a, {**a, where: {**a[where], "first_goal": "0"}})

    def test_grid_identity(self):
        a = audit_grid()
        self.assertEqual(a["base"], 8668)
        self.assertEqual(a["new"], 640)
        self.assertGreater(a["extended"], 9900)
        self.assertLess(a["extended"], 10104)
