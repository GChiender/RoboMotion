import unittest
import numpy as np


class Chain(unittest.TestCase):
    def test_causal_mark(self):
        from long_chain import stand_ticks

        trace = np.zeros((400, 3))
        trace[[105, 180, 256], 2] = 0.1
        self.assertEqual(stand_ticks(trace), [255, 331])
        self.assertEqual(stand_ticks(trace[:255]), [])
        self.assertEqual(stand_ticks(np.zeros((500, 3))), [])

    def test_board(self):
        import long_chain as ch

        d = ch.source(0)
        self.assertEqual(len(d["edges_ns"]), 4)
        t = d["board_ns"]
        self.assertTrue(np.all(np.diff(t) == 20_000_000))
        self.assertTrue(np.array_equal(ch.tail(d)["u"], d["u"][1217:]))
        self.assertEqual(ch.recording("second")["board_ns"][0] - t[1217], 6845)
        self.assertEqual(len(ch.stand_ticks(d["u"])), 1)
        for age in (-1, 20_000_000):
            with self.assertRaises(ValueError):
                ch.source(age)

    def test_integrity(self):
        from long_chain import summarize

        with self.assertRaises(ValueError):
            summarize([])
