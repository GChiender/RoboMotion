"""B1/B2: the IMU and all joints must remain quiet throughout the dwell."""

import unittest
import numpy as np
import timeline as tl


class Timeline(unittest.TestCase):
    def test_quiet_requires_complete_run(self):
        q = [False] + [True] * 9 + [False] + [True] * 10
        self.assertEqual(tl.confirm(q), 20)
        self.assertIsNone(tl.confirm(q[:-1]))

    def test_feedback_zero_not_a_sequence(self):
        raw, cs = tl.load()
        item, _ = tl.timing(raw, cs[0])
        self.assertNotIn("state_heart_errors", item)
        self.assertEqual(item["state_heart"], "constant_zero")
        self.assertEqual(item["target_heart_errors"], 0)

    def test_no_anticipation(self):
        times = np.array([1, 4, 7, 12], dtype="int64") * tl.MS
        self.assertEqual(
            tuple(tl.changed_at(times, np.array([1, 1, 0, 0]), 7 * tl.MS)),
            (4 * tl.MS, 7 * tl.MS),
        )
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            tl.changed_at(times, np.array([1, 0, 1, 0]), 9 * tl.MS)

    def test_strict_limits_and_worst_axis(self):
        rate = np.zeros((4, 3))
        rate[1, 0] = 0.08
        dq = np.zeros((4, 16))
        dq[2, 15] = -0.15
        np.testing.assert_array_equal(
            tl.still(rate, dq, np.array([-1, -1, -1, -0.98])), [1, 0, 0, 0]
        )

    def test_chain_and_order(self):
        raw, cs = tl.load()
        np.testing.assert_array_equal(raw["joint_names"], tl.NAMES)
        self.assertEqual(
            [c.tag for c in cs if c.status == "incomplete"], ["D06", "D07"]
        )
        for c in cs:
            i, r = tl.timing(raw, c)
            self.assertEqual(len(r), 31)
            self.assertEqual(i["shaped_zero_from_grid_ms"], 360)
            self.assertAlmostEqual(
                i["err_original_end_deg"],
                sum(
                    i[k]
                    for k in [
                        "err_to_kd_deg",
                        "err_kd_to_zero_deg",
                        "err_zero_to_600_deg",
                        "tail_deg",
                    ]
                ),
            )
            self.assertLess(abs(i["gyro_minus_imu_deg"]), 0.01)
