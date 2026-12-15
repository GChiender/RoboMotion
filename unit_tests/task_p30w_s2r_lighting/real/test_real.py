import unittest
import numpy as np
from s2r_lighting import real_eval as ev


def textured():
    x = np.full((54, 96, 3), 65, np.uint8)
    x[27:] = 205
    return x


class Real(unittest.TestCase):
    def test_rgb_order_and_size(self):
        src = np.full((720, 1280, 3), (16, 42, 202), np.uint8)
        small = ev.reduce_bgr(src)
        self.assertIsNotNone(small)
        self.assertEqual(small.shape, (54, 96, 3))
        np.testing.assert_array_equal(small[0, 0], [202, 42, 16])
        with self.assertRaises(ValueError):
            ev.reduce_bgr(textured())

    def test_six_and_full_have_different_support(self):
        x = textured()
        x[:, :10] = 128
        x[26, 0] = 157
        z = ev.inspect(x)
        self.assertIsNotNone(z)
        self.assertEqual((z['same_l'], z['full_l'], z['six_l']), (9, 9, 10))
        self.assertEqual((z['reason'], z['offline']), ('six', 0))
        self.assertGreater(z['texture_l'], 0)
        x[26, 0] = 146
        z = ev.inspect(x)
        self.assertEqual((z['same_l'], z['full_l'], z['offline']), (9, 10, 2))

    def test_signal_priority(self):
        x = np.zeros_like(textured())
        x[1, :9] = (166, 93, 93)
        z = ev.inspect(x)
        self.assertIsNotNone(z)
        self.assertEqual((z['red'], z['reason']), (9, 'raw2'))
        x[18:36] = 45
        z = ev.inspect(x)
        self.assertEqual((z['vote'], z['reason'], z['offline']), (1, 'alarm', 1))
        x[1, 8] = (165, 93, 93)
        self.assertEqual(ev.inspect(x)['reason'], 'six')

    def test_arms_keep_base(self):
        x = textured()
        for kind, width, expected in [('gray', 12, 2), ('partial', 8, 0), ('stripe', 12, 0), ('ramp', 12, 0)]:
            left = ev.alter(x, kind, 'l')
            self.assertIsNotNone(left)
            np.testing.assert_array_equal(left[:, width:], x[:, width:])
            np.testing.assert_array_equal(left[:, ::-1], ev.alter(x, kind, 'r'))
            self.assertEqual(ev.inspect(left)['vote'], expected)
        self.assertEqual(ev.inspect(ev.alter(x, 'black', 'both'))['reason'], 'raw2')
        np.testing.assert_array_equal(x, textured())
        with self.assertRaises(ValueError):
            ev.alter(x, 'gray', 'both')

    def test_runs_split_on_gaps_causes_and_cameras(self):
        rows = [dict(event='D1', camera=cam, seq=n, board_ns=t*1_000_000, reason=r)
                for cam, n, t, r in [('a', 1, 0, 'six'), ('a', 2, 100, 'six'),
                                      ('a', 3, 300, 'six'), ('a', 5, 400, 'six'),
                                      ('a', 6, 500, 'clear'), ('a', 7, 600, 'quick'),
                                      ('a', 8, 700, 'alarm'), ('b', 9, 800, 'alarm')]]
        self.assertEqual([(r['n'], r['span_ms']) for r in ev.runs(rows)],
                         [(2, 100), (1, 0), (1, 0), (1, 0), (1, 0), (1, 0)])

    def test_original_invalids_do_not_become_detections(self):
        pairs = [(i, dict(vote=j, offline=k, reason=r)) for i, j, k, r in
                 [(0, 2, 0, 'six'), (0, 0, 0, 'clear'), (1, 1, 1, 'alarm'), (2, 2, 2, 'quick')]]
        z = ev.transitions(pairs)
        self.assertIsNotNone(z)
        self.assertEqual((z['base0'], z['n02'], z['n22'], z['n11'], z['base0_full2']), (2, 1, 1, 1, 0))


class Evidence(unittest.TestCase):
    def test_authentication(self):
        from s2r_lighting import real_run as rr
        from s2r_reserve import cam_source as src
        row = src.load(src.OLD/'原帧.csv')[0]
        with self.assertRaises(ValueError):
            rr.read_one(dict(row, sha256='0'*64))
        with self.assertRaises(ValueError):
            rr.read_one(dict(row, board_ns=0))

    def test_coverage(self):
        from s2r_lighting import real_run as rr
        rows = [dict(event='D1', camera='video2', seq=n, board_ns=t*1_000_000)
                for n, t in [(1, 0), (2, 100), (4, 312)]]
        z = rr.coverage(rows)
        self.assertIsNotNone(z)
        self.assertEqual((z['missing'], z['span_ms'], z['large_gaps']), (1, 312, 1))
        with self.assertRaises(ValueError):
            rr.coverage(rows[::-1])
        with self.assertRaises(ValueError):
            rr.coverage(rows + [dict(rows[-1], camera='video0', seq=5, board_ns=400_000_000)])
