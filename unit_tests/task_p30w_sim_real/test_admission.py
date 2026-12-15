import unittest

import numpy as np

from admission import check_imu, turn_issues


class Admission(unittest.TestCase):
    def test_final_angle_can_hide_wrong_motion(self):
        self.assertEqual(turn_issues(-.77, 13.47, 40., 2.15, -1.22),
                         ["trajectory", "tilt", "return_direction"])

    def test_boundary_is_inclusive_and_two_sided(self):
        for sign in (1, -1):
            self.assertEqual(turn_issues(sign, 1, 5, sign, sign), [])
            self.assertEqual(turn_issues(sign*1.01, 1, 5, sign, sign), ["terminal"])

    def test_unchanged_raw_imu_even_if_orientation_updates(self):
        times = np.arange(21, dtype=np.int64) * 5_000_000
        imu = np.ones((21, 10))
        imu[:, 6] += np.arange(21)/100
        check_imu(times[:-1], imu[:-1])
        with self.assertRaisesRegex(ValueError, "frozen"):
            check_imu(times, imu)
        imu[10, 2] += .05
        check_imu(times, imu)

    def test_invalid_summary_never_passes(self):
        with self.assertRaises(ValueError):
            turn_issues(0, float("nan"), 0, 1, 1)

    def test_held_out_capture_must_not_reuse_a_source(self):
        from admission import check_partition
        import copy
        pairs = [dict(session="A",capture_id="a",anchors=[10],native_sha256="h1"),
                 dict(session="C",capture_id="c",anchors=[40],native_sha256="h2")]
        check_partition(pairs)
        for name in ("capture_id","anchors","native_sha256"):
            changed = copy.deepcopy(pairs)
            changed[1][name] = changed[0][name]
            with self.subTest(field=name), self.assertRaises(ValueError):
                check_partition(changed)

    def test_command_counter_rollover_and_dropped_frame(self):
        from admission import check_heart
        seq = np.tile([[198],[199],[0],[1]], (1,16))
        check_heart(seq)
        seq[2,5] = 1
        with self.assertRaises(ValueError):
            check_heart(seq)
