from clock_frames import causal_index, observations, alignment
from time_weights import ca
import numpy as np
import unittest


class Samples(unittest.TestCase):
    def test_no_wraparound(self):
        for v, i, age in zip(
            [3, 5, 9, 13, 16], [None, 0, 1, 1, None], [None, 0, 0, 4, None], strict=True
        ):
            self.assertEqual(
                causal_index(np.array([5, 9, 19], dtype=np.int64), v, 4), (i, age)
            )

    def test_measured_coverage(self):
        a, b = alignment(ca.raw(), ca.read(ca.METADATA))
        self.assertEqual(len(a), 1152)
        self.assertEqual(len(b), 2)
        self.assertEqual(sum(r["imu_nearest_future"] for r in a), 525)
        self.assertTrue(all(r["imu_prior_ns"] >= 0 for r in a))
        self.assertTrue(
            all(
                r["imu_index"] != ""
                and r["target_index"] != ""
                and r["state_index"] != ""
                for r in a
            )
        )
        self.assertTrue(any(r["cmd_index"] == "" for r in a))
        self.assertEqual(
            sum(r["block"] in ("D04", "D05", "D06", "D07") for r in a), 805
        )

    def test_same_interval(self):
        a = observations()
        self.assertEqual(len(a), 2017 + 2069)
        self.assertTrue(all(r["source"] in ("D04", "D05") for r in a))
