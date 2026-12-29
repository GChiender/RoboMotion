import unittest
from guard_review import summarize, detail, base, combine
from review import BASE, rows


class Complete(unittest.TestCase):
    def test_summary_must_count_all_inputs(self):
        a = rows(BASE / "fine_conditions/driver.csv")
        b = summarize(a)
        self.assertEqual((b["count"], b["failed"], b["motions"]), (96, 0, 12))
        with self.assertRaises(ValueError):
            summarize(a + [a[0]])
        with self.assertRaises(ValueError):
            summarize(a[:-1], all_delays=True)
        with self.assertRaises(ValueError):
            summarize(a[:-1] + [{**a[-1], "error": "2.6"}])

    def test_nonempty_errors_and_row_validation(self):
        a = rows(BASE / "queue_margin/failed.csv")
        d = summarize(a, all_delays=False)
        self.assertEqual(d["failed"], 6)
        self.assertEqual(d["failure_types"]["cycle_psi_dot"], 3)
        self.assertEqual(d["failure_types"]["error"], 3)
        self.assertEqual(d["motions"], 5)
