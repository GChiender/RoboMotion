import unittest
from p30w_console.control import Gate, SPEEDS, ZERO, vector


class Turn(unittest.TestCase):
    def test_both_channels(self):
        for speed in SPEEDS:
            for key, (x, y) in dict(w=(1, 0), s=(-1, 0), a=(0, 1), d=(0, -1)).items():
                for rot, sign in [("q", 1), ("e", -1)]:
                    for keys in [key + rot, rot + key]:
                        with self.subTest(keys=keys, speed=speed):
                            try:
                                got = vector(keys, speed)
                            except ValueError:
                                got = None
                            self.assertEqual(
                                got, (speed * x, speed * y, sign * 2 * speed)
                            )

    def test_bad_request(self):
        for key in [
            None,
            False,
            0,
            {},
            [],
            ["w", "q"],
            "",
            "qQ",
            "qe",
            "ww",
            "ws",
            "ad",
            "wa",
            "wd",
            "wqe",
            "qee",
            "waq",
            "w ",
            "x",
        ]:
            with self.assertRaises(ValueError):
                vector(key, 0.25)

    def test_partial_release(self):
        for key, expected in [("w", (0.25, 0, 0)), ("e", (0, 0, -0.5))]:
            g = Gate()
            g.update("drive", 0, key=key, value=0.25)
            try:
                g.update("drive", 0.1, key="we", value=0.25)
            except ValueError:
                pass
            self.assertEqual(g.request(0.2), (0.25, 0, -0.5))
            g.update("drive", 0.21, key=key, value=0.25)
            self.assertEqual(g.request(0.22), expected)
            g.update("zero", 0.23)
            self.assertEqual(g.request(0.23), ZERO)

    def test_watchdog(self):
        g = Gate()
        try:
            g.update("drive", 0, key="wq", value=0.35)
        except ValueError:
            pass
        self.assertEqual(g.request(0.349), (0.35, 0, 0.7))
        self.assertEqual(g.request(0.35), ZERO)
        g.update("drive", 0.4, key="qw", value=0.35)
        g.update("pause", 0.45)
        g.update("play", 0.46)
        self.assertEqual(g.request(0.47), ZERO)
