import unittest
from p30w_console.control import Gate, vector, ZERO
from p30w_console.export import manual_inputs, csv_rows


class Speed(unittest.TestCase):
    def test_pairs(self):
        for v, w in [
            (0, 0.41),
            (0.23, 0),
            (0.25, 0.7),
            (0.35, 0.3),
            (0.17, 0.59),
            (0.01, 0.01),
            (0, 0),
        ]:
            for k, expected in [
                ("wq", (v, 0, w)),
                ("es", (-v, 0, -w)),
                ("a", (0, v, 0)),
                ("q", (0, 0, w)),
                ("de", (0, -v, -w)),
            ]:
                try:
                    actual = vector(k, v, w)
                except TypeError:
                    actual = None
                self.assertEqual(actual, expected)

    def test_change(self):
        g = Gate()
        for n, (v, w) in enumerate([(0.25, 0.5), (0.25, 0.32), (0.14, 0.32)]):
            try:
                g.update("drive", n * 0.1, key="we", value=v, yaw=w)
            except TypeError:
                pass
            self.assertEqual(g.request(n * 0.1), (v, 0, -w))
        self.assertEqual(g.request(0.56), ZERO)

    def test_invalid(self):
        for v, w in [
            (0.21, -1),
            (0.21, 0.71),
            (0.21, True),
            (0.21, None),
            (0.21, 0.435),
            (0.21, float("nan")),
            (None, 0.1),
            (0.351, 0.2),
            (-0.1, 0.2),
            (0.201, 0.2),
        ]:
            with self.assertRaises(ValueError):
                vector("wq", v, w)

    def test_new_and_old_resume(self):
        for v, w in [
            (0.25, 0.7),
            (0.17, 0.59),
            (0.23, 0),
            (0, -0.35),
            (0.15, 0.3),
            (0.25, -0.5),
            (0.35, 0.7),
        ]:
            rows = [
                list(map(str, r))
                for r in csv_rows(
                    "P75",
                    "clear",
                    "manual",
                    [[0] * 46] * 2,
                    [[0, -1, 0, 0, 0, v, 0, w]],
                    [[[0] * 6] * 16],
                )
            ]
            try:
                got = manual_inputs(rows)
            except ValueError:
                got = None
            self.assertEqual(got, ("P75", [(v, 0, w)]))


class ReplayFormat(unittest.TestCase):
    def test_exported_zero(self):
        for v, y, w in [
            (0, 0, 0.41),
            (0.25, 0, 0),
            (0.23, 0.0, -0.35),
            (0, 0, 0),
            (-0.0, 0.0, 0.5),
        ]:
            rows = [
                list(map(str, r))
                for r in csv_rows(
                    "P44",
                    "clear",
                    "manual",
                    [[0] * 46] * 2,
                    [[0, -1, 0, 0, 0, v, y, w]],
                    [[[0] * 6] * 16],
                )
            ]
            _, commands = manual_inputs(rows)
            self.assertEqual(list(map(str, commands[0])), rows[1][9:12])
