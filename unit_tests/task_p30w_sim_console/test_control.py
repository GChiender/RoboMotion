import unittest
from p30w_console.control import Gate, vector


class Input(unittest.TestCase):
    def test_pure(self):
        for k, p in zip(
            "wsadqe",
            [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)],
        ):
            v = vector(k, 0.25)
            self.assertEqual(tuple((x > 0) - (x < 0) for x in v), p)

    def test_no_combo(self):
        with self.assertRaises(ValueError):
            vector("wa", 0.25)

    def test_speed(self):
        for v in [-1, 0.191, float("nan"), True, 1.01]:
            with self.assertRaises(ValueError):
                vector("w", v)

    def setUp(self):
        self.g = Gate()

    def test_single(self):
        self.g.update("step", 0)
        self.assertTrue(self.g.permit(0))
        self.assertFalse(self.g.permit(0.03))

    def test_paused(self):
        self.assertFalse(self.g.permit(0))

    def test_run(self):
        self.g.update("play", 0)
        self.assertTrue(self.g.permit(0.01))
        self.assertFalse(self.g.permit(0.011))
        self.assertTrue(self.g.permit(0.031))

    def test_rate(self):
        self.g.update("rate", 0, value=4)
        self.g.update("play", 0)
        self.assertTrue(self.g.permit(0))
        self.assertTrue(self.g.permit(0.006))

    def test_bad(self):
        for k in [False, True, 0, 3, 99]:
            with self.assertRaises(ValueError):
                self.g.update("rate", 0, value=k)

    def test_old(self):
        self.g.update("play", 0)
        self.assertFalse(self.g.permit(3))
        self.assertFalse(self.g.run)

    def test_ping(self):
        self.g.update("play", 0)
        self.g.update("heartbeat", 1)
        self.assertTrue(self.g.permit(2))

    def test_hold(self):
        self.g.update("drive", 0, key="a", value=0.25)
        self.assertEqual(self.g.request(0.2), (0, 0.25, 0))
        self.assertEqual(self.g.request(0.41), (0, 0, 0))

    def test_pause(self):
        self.g.update("drive", 0, key="w", value=0.25)
        self.g.update("pause", 0.05)
        self.g.update("play", 0.1)
        self.assertEqual(self.g.request(0.2), (0, 0, 0))

    def test_zero(self):
        self.g.update("drive", 0, key="w", value=0.25)
        self.g.update("zero", 0.1)
        self.assertEqual(self.g.request(0.19), (0, 0, 0))
        self.assertTrue(self.g.run)

    def test_unknown(self):
        with self.assertRaises(ValueError):
            self.g.update("move", 0)
