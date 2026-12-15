import unittest
from p30w_console.control import vector, Gate, ZERO
from p30w_console.sim import catalog
from p30w_console.export import manual_inputs, csv_rows


class Forward(unittest.TestCase):
    def test_catalog(self):
        self.assertEqual(catalog()["linear"][-1], 1)
        self.assertEqual(len(catalog()["linear"]), 101)
        self.assertEqual(catalog()["angular"][-1], 0.70)

    def test_boundary(self):
        for s in [0.35, 0.36, 0.7, 0.99, 1.0]:
            for key, w in [("wq", 0.53), ("ew", -0.53), ("w", 0)]:
                with self.subTest(s=s, key=key):
                    try:
                        r = vector(key, s, 0.53)
                    except ValueError:
                        r = None
                    self.assertEqual(r, (s, 0, w))

    def test_straight(self):
        try:
            r = vector("w", 1)
        except ValueError:
            r = None
        self.assertEqual(r, (1, 0, 0))

    def test_direction(self):
        for k, xy in [("s", (-0.35, 0)), ("a", (0, 0.35)), ("d", (0, -0.35))]:
            try:
                r = vector(k + "q", 1, 0.3)
            except ValueError:
                r = None
            self.assertEqual(r, (*xy, 0.3))

    def test_invalid(self):
        for x in [1.001, 1.01, -0.2, 0.355, True, None, float("nan"), float("inf")]:
            with self.assertRaises(ValueError):
                vector("w", x, 0.4)

    def test_expiry(self):
        g = Gate()
        try:
            g.update("drive", 0, key="we", value=1, yaw=0.5)
        except ValueError:
            pass
        self.assertEqual(g.request(0.34), (1, 0, -0.5))
        self.assertEqual(g.request(0.35), ZERO)

    def rows(self, x, y=0):
        return [
            list(map(str, r))
            for r in csv_rows(
                "P44",
                "clear",
                "manual",
                [[0] * 46] * 2,
                [[0, -1, 0.02, 0, 0.04, x, y, 0.5]],
                [[[0] * 6] * 16],
            )
        ]

    def test_csv(self):
        for x in [1, 1.0, 0.40, 0.98]:
            row = self.rows(x)
            try:
                result = manual_inputs(row)
            except ValueError:
                result = None
            self.assertIsNotNone(result)
            self.assertEqual(list(map(str, result[1][0])), row[1][9:12])

    def test_csv_bounds(self):
        for x, y in [(1.01, 0), (-0.36, 0), (0, 0.36), (0, -1), (0.3, 0.3)]:
            with self.assertRaises(ValueError):
                manual_inputs(self.rows(x, y))


class ResumeHistory(unittest.TestCase):
    def test_earlier_turns_survive_restart(self):
        from p30w_console.radius import Turns

        turns = Turns()
        for i in range(11):
            for k in range(25):
                turns.observe(
                    [i * 520 + k * 20, -1, 0.25, 0, 0.5, 0.25, 0, 0.5], [0, 0, 0]
                )
            turns.finish()
        self.assertEqual(len(turns.history), 11)
