import unittest
from entry_proof import review, select, read_saved, rerun, CASE, failing
from guard_review import ident


class RawProof(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d, cls.saved = rerun("horizon", CASE)

    def test_known_issue_not_accepted(self):
        proof = review(self.d, self.saved)
        self.assertEqual(proof["wheel"], 1)
        self.assertEqual(proof["fail"], 1)
        self.assertEqual(proof["wheel_motor"], "FR")
        self.assertEqual(proof["wheel_tick"], 353)
        self.assertEqual(proof["over"], 0)
        self.assertEqual(proof["sender"], "horizon")
        self.assertEqual(failing(self.saved), ["wheel"])
        with self.assertRaises(ValueError):
            review(self.d, dict(self.saved, wheel="0"))

    def test_detect_corrupt_trace(self):
        for key, path in [
            ("packet", (9, 0)),
            ("gyro", (2, 0)),
            ("mit", (41, 12, 1)),
            ("normal", (0, 0)),
            ("clips", (0, 0)),
            ("body", (29, 5)),
            ("request", (3,)),
            ("reference", (10,)),
        ]:
            t = self.d[key].copy()
            t[path] += 2500
            with self.assertRaises((ValueError, AssertionError), msg=key):
                review({**self.d, key: t}, self.saved)

    def test_stored_and_missing(self):
        r = read_saved("horizon", "screen", CASE)
        self.assertEqual(ident(r), CASE)
        self.assertEqual(select("horizon", CASE), "screen")
        with self.assertRaises(ValueError):
            select("horizon", ("nominal", (1, 0.87, -1.3, 132, 5, 35)))
        with self.assertRaises(ValueError):
            read_saved("no", "screen", CASE)

    def test_nominal_replay(self):
        key = ("nominal", (-1, 0.7, 1.3, 150, 1, 50))
        d, a = rerun("ramp", key)
        proof = review(d, a)
        self.assertEqual(proof["fail"], 0)
        self.assertEqual(proof["wheel_tick"], -1)
        self.assertEqual(proof["wheel_motor"], "")
        self.assertEqual(failing(a), [])
