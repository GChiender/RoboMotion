from motion_catalog import reference, build, read_case, decode, replay
from review import BASE
from joint_guard import data
import unittest


class VerifiedCatalog(unittest.TestCase):
    def test_keys(self):
        self.assertEqual(decode("mirror-00001"), ("mirror", 0))
        for n in (
            "dev-00000",
            "../dev-00003",
            "real-00001",
            "short-03012",
            "dev-1",
            "extra-100001",
            "trial-1",
        ):
            with self.subTest(n=n), self.assertRaises(ValueError):
                decode(n)
        r = read_case("focus-00001")
        self.assertEqual(r, data(BASE / "fading_focus")[0])

    def test_collation(self):
        a = data(BASE / "fading_focus")
        b = build({"focus": a})
        self.assertEqual(len(b), 352)
        self.assertEqual(b[0]["case"], "focus-00001")
        self.assertEqual(sum(x["pass1"] for x in b), 292)
        self.assertTrue(all(not x["fail"] for x in b))
        with self.assertRaises(ValueError):
            build({"focus": a[::-1]})

    def test_replay(self):
        s, t = replay("focus-00001")
        self.assertFalse(s["hardware"] or s["training"])
        self.assertTrue(s["all_pass"] and s["matched"])
        self.assertEqual(s["case"], "focus-00001")
        self.assertEqual(t[0]["request"][-500:].any(), False)
