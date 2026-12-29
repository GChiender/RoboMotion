import unittest
from review import BASE, rows
from heading_drivers import reasons, check_matrix, named


class DriverCases(unittest.TestCase):
    def test_account_for_motion_gaps(self):
        row = rows(BASE / "fine_probe/focus_0000.csv")[0]
        self.assertEqual(reasons(row), [])
        for k in [
            "clips",
            "pre",
            "wheel",
            "error",
            "short_error",
            "first_error",
            "cycle_wz",
            "cycle_psi_dot",
        ]:
            with self.subTest(k=k):
                x = row | {k: "3", "failed": "1"}
                self.assertIn(k, reasons(x))
        self.assertIn("quiet500", reasons(row | {"quiet500": "0", "failed": "1"}))
        with self.assertRaises(ValueError):
            reasons(row | {"cycle_wz": "1.31"})
        with self.assertRaises(ValueError):
            reasons(row | {"cycle_wz": "nan"})

    def test_original_against_recomputed_delays(self):
        s = rows(BASE / "fine_probe/focus_0000.csv")
        a = rows(BASE / "fine_conditions/driver.csv")
        data = {named(v): v for v in s}
        self.assertEqual(len(check_matrix(data, a)), 96)
        for x in [a[1:], a + [a[0]], a[1:] + [dict(a[0], packet_hash="bad")]]:
            with self.assertRaises(ValueError):
                check_matrix(data, x)
