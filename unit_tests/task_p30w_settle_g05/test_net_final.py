import unittest
from review import BASE, ROOT, rows, check, key
from net_review import ID
from net_final_review import read, join, contrast, first, allticks


class FinalAudit(unittest.TestCase):
    def test_earlier_rejections_cannot_appear_as_valid(self):
        old = read(BASE / "ticks", "side", allow_failure=True)
        new = read(BASE / "stop", "side")
        self.assertEqual(len(old), 60)
        with self.assertRaises(ValueError):
            read(BASE / "ticks", "side")
        info, pairs = contrast(old, new)
        self.assertEqual((info["attempts"], info["failed"], info["later"]), (60, 1, 0))
        self.assertEqual(len(pairs), 60)
        bad = next(k for k in old if old[k]["failed"] == "1")
        for change in (
            {"prior_sha": "a" * 64},
            {"first_s": "88"},
            {"target_deg": "9"},
            {"restart_yaw": "1"},
            {"g": "7"},
            {"failed": "1"},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                contrast(old, {**new, bad: {**new[bad], **change}})

    def test_repeated_sources_must_match(self):
        a = read(BASE / "stop", "side")
        self.assertEqual(join(dict(a), a), len(a))
        k = next(iter(a))
        with self.assertRaises(ValueError):
            join(dict(a), {k: {**a[k], "mit_hash": "g"}})

    def test_pilot_fault_preserved(self):
        self.assertEqual(first(), 1)

    def test_early_stop_followed_by_no_further_motion(self):
        x = allticks()
        self.assertEqual(x["count"], 11)
        self.assertEqual(x["movement_after_zero"], 0)
