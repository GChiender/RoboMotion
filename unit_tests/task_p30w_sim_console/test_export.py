import unittest
from p30w_console.export import csv_rows


class Export(unittest.TestCase):
    def setUp(self):
        self.states = [list(range(46)), list(range(46, 92))]
        self.actions = [[0, 1, 0.1, -0.05, 0.08, 0.2, -0.1, 0.1]]
        self.mits = [[[10 * i + j for j in range(6)] for i in range(16)]]

    def run_test(self):
        return list(
            csv_rows("P75", "clear", "manual", self.states, self.actions, self.mits)
        )

    def test_alignment(self):
        fields, values = self.run_test()
        self.assertEqual(len(set(fields)), len(values))
        row = dict(zip(fields, values, strict=True))
        self.assertEqual((row["cmd_ms"], row["state_ms"]), (0, 20))
        self.assertEqual(row["site"], "P75")
        self.assertEqual(row["mode"], "manual")
        self.assertEqual(row["base_x_m"], 46)
        self.assertEqual(row["FL_hip_q"], 59)
        self.assertEqual(row["RR_wheel_dq"], 90)
        self.assertEqual(row["FR_thigh_kp"], 53)
        self.assertEqual(row["RR_wheel_limit"], 155)
        self.assertEqual(row["cmd_vy_m_s"], -0.05)

    def test_missing(self):
        self.states.pop()
        with self.assertRaises(ValueError):
            self.run_test()

    def test_time(self):
        self.actions[0][0] = -20
        with self.assertRaises(ValueError):
            self.run_test()

    def test_short(self):
        self.mits[0].pop()
        with self.assertRaises(ValueError):
            self.run_test()

    def test_empty(self):
        self.states.pop()
        self.actions = []
        self.mits = []
        with self.assertRaises(ValueError):
            self.run_test()
