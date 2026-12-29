import unittest
from review import rows, BASE
from fine_conditions import checks, verify_imu, inputs
from net_review import ID


class Checks(unittest.TestCase):
    def test_packet_guards(self):
        x = rows(BASE / "fine_probe/focus_0000.csv")
        self.assertEqual(len(x), 12)
        for r in x:
            verify_imu(r)
        for k in (
            "frames",
            "packet_hash",
            "fine_onset",
            "imu_release",
            "release_deg",
            "fine_release",
        ):
            with self.subTest(name=k), self.assertRaises(ValueError):
                verify_imu({**x[0], k: "0"})

    def test_scope(self):
        self.assertEqual(len(inputs("driver")), 96)
        self.assertEqual(len(inputs("site")), 68)
        self.assertEqual(len(set(inputs("driver"))), 96)
        self.assertEqual(len(set(inputs("site"))), 68)
