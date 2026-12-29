import unittest
from heading_repeat import choose, verify_row, FIELDS
from review import BASE, rows


class Repeat(unittest.TestCase):
    def test_choose_both_turns_without_duplicates(self):
        a = rows(BASE / "fine_probe/focus_0000.csv")
        named = choose(a)
        self.assertEqual({k[0] for k in named}, {-1, 1})
        self.assertLessEqual(len(named), len(a))
        self.assertEqual({f for v in named.values() for f in v}, set(FIELDS))
        with self.assertRaises(ValueError):
            choose(a + [a[0]])

    def test_change_in_any_part_is_detected(self):
        a = rows(BASE / "fine_probe/focus_0000.csv")[0]
        verify_row(a, dict(a))
        for k in [
            "mit_hash",
            "packet_hash",
            "cycle_rl_n",
            "cycle_wz",
            "status",
            "prior_sha",
        ]:
            with self.assertRaises(ValueError):
                verify_row(a, dict(a) | {k: "different"})
        with self.assertRaises(ValueError):
            verify_row(a, dict(a) | {"new": "0"})
