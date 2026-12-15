import unittest
from verify_cameras import sequence_gaps, nearest_deltas, time_windows


class TestCameraChecks(unittest.TestCase):
    def test_sequence_epoch(self):
        frames = [
            dict(camera_epoch=e, sequence=n)
            for e, n in [(1, 2**32 - 1), (1, 0), (1, 3), (2, 1)]
        ]
        self.assertEqual(sequence_gaps(frames), [(0, 3)])

    def test_independent_clock(self):
        self.assertEqual(nearest_deltas([20, 25, 50], [20, 26, 49, 53]), [0, 1, 1])
        with self.assertRaises(ValueError):
            nearest_deltas([20, 25], [0, 4, 1])

    def test_short_common(self):
        self.assertEqual(time_windows(13, 25), [("common", 13)])
        self.assertEqual(
            time_windows(0, 61 * 10**9), [("common", 0), ("final_60s", 10**9)]
        )
        with self.assertRaises(ValueError):
            time_windows(51, 25)
