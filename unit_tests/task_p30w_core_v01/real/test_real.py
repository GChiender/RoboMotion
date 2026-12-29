import unittest
import numpy as np

from core_v01 import real


class Quality(unittest.TestCase):
    def test_gap_hidden_between_policy_ticks(self):
        # A 6 ms gap falls entirely between two 20 ms decisions.
        ts = np.array([0, 2, 4, 10, 12, 14, 16, 18, 20], dtype=np.int64) * 10**6
        with self.assertRaisesRegex(ValueError, "state"):
            real.check_clock(ts, "state")

    def test_quality_events(self):
        for key, data in [('state', np.zeros((4, 16, 8))),
                          ('imu', np.ones((4, 10))),
                          ('target', np.zeros((4, 16, 7)))]:
            if key == 'state':
                data[1, 9, 6] = 1
            if key == 'target':
                data[:, :, 6] = np.array([198, 199, 0, 2])[:, None]
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                real.check_values(data, key)
        data[:, :, 6] = np.array([198, 199, 0, 1])[:, None]
        real.check_values(data, 'target')


class Archive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = real.checked(real.MEASURED, real.SHA)

    def test_reproduce_original(self):
        a, q = real.window(self.raw, 1)
        before = real.reference('second', a)
        self.assertEqual(len(before), 1166)
        self.assertEqual(len(q['imu']['host_over_20ms_board_ns']), 3)
        self.assertEqual(max(abs(a['u'][:, :2].ravel())), 0)
        self.assertTrue((a['requested_ns'] <= a['board_ns']).all())
        self.assertAlmostEqual(real.score(a, before)['yaw_rmse_deg'], 3.3357216654, 8)
        m = real.score(a, before)
        self.assertAlmostEqual(m['worst_leg_rad'], .0604, 4)
        self.assertAlmostEqual(m['worst_wheel_rad_s'], 2.892, 3)
        self.assertEqual(m['events'][0]['onset_ms'], 240.)
        self.assertEqual(len(m['leg_q_wheel_dq_rmse']), 16)

    def test_axis_reindex_ignores_array_order(self):
        expected, _ = real.window(self.raw, 0)
        reverse = dict(self.raw, joint_names=self.raw['joint_names'][::-1],
                       state=self.raw['state'][:, ::-1], target=self.raw['target'][:, ::-1])
        actual, _ = real.window(reverse, 0)
        self.assertEqual(len(expected['board_ns']), 1142)
        for key in ['u', 'state', 'target']:
            np.testing.assert_array_equal(expected[key], actual[key])
        reverse['joint_names'] = reverse['joint_names'].copy()
        reverse['joint_names'][0] = reverse['joint_names'][1]
        with self.assertRaises(ValueError):
            real.window(reverse, 0)

    def test_future_cannot_change_commands(self):
        expected, _ = real.window(self.raw, 0)
        changed = dict(self.raw, cmd=self.raw['cmd'].copy())
        changed['cmd'][changed['cmd_board_ns'] > expected['board_ns'][300], 2] *= -1
        actual, _ = real.window(changed, 0)
        np.testing.assert_array_equal(expected['u'][:301], actual['u'][:301])
        self.assertFalse(np.array_equal(actual['u'], expected['u']))

    def test_missing_events_are_unverified(self):
        a, _ = real.window(self.raw, 0)
        v = np.zeros(len(a['u']))
        self.assertIsNone(real.motion_events(a, v, v)[0]['onset_ms'])
        self.assertIsNone(real.motion_events(a, v, v+1)[1]['first_quiet_ms'])

    def test_initial_sample_applied_before_first_command(self):
        a, _ = real.window(self.raw, 1)
        trace = real.rollout(a['u'][:6], real.observed_initial(a))
        y = trace['sim'][0]
        np.testing.assert_allclose(y[10:26], a['state'][0, :, 0])
        np.testing.assert_allclose(y[26:42], a['state'][0, :, 1])
        np.testing.assert_allclose(y[7:10], a['imu'][0, 3:6])
        np.testing.assert_allclose(y[3:7], a['imu'][0, [9, 6, 7, 8]], atol=1e-5)
        self.assertEqual(len(trace['sim']), 6)

    def test_timing_only_archived(self):
        r = real.latency_reference()
        self.assertEqual(r['core_verified_axes'], [])
        self.assertEqual({p['axis'] for p in r['same_mit_archived_only']},
                         {'RL_foot_joint', 'FR_foot_joint', 'RR_foot_joint'})

    def test_rollout_prefix(self):
        a, _ = real.window(self.raw, 0)
        first = a['u'][:26].copy()
        altered = first.copy()
        altered[20:, 2] *= -1
        r = real.rollout(first)
        r2 = real.rollout(altered)
        for key in ('sim', 'acc', 'mit', 'accepted'):
            np.testing.assert_array_equal(r[key][:20], r2[key][:20])

    def test_internal_gyro_check_handles_multiple_turns_and_rate_sign(self):
        t = np.arange(8000, dtype=np.int64) * 5_000_000
        imu = np.zeros((len(t), 10))
        imu[:, 5] = 1
        imu[:, 8] = np.sin(t / 2e9)
        imu[:, 9] = np.cos(t / 2e9)
        self.assertLess(real.attitude_check(imu, t)['peak_delta_deg'], 1e-7)
        imu[:, 5] *= -1
        self.assertGreater(real.attitude_check(imu, t)['peak_delta_deg'], 360)

    def test_controller_input_is_delayed(self):
        a, _ = real.window(self.raw, 1)
        trace = real.rollout(a['u'][:8], real.observed_initial(a))
        self.assertEqual(trace['inputs'].shape, (8, 38))
        np.testing.assert_array_equal(trace['inputs'][0, 6:22], a['state'][0, :, 0])
        # The real initial frame seeds the controller. The second observation
        # is sampled before the second decision from that world's own dynamics.
        self.assertGreater(np.max(abs(trace['inputs'][1, 6:22] - trace['sim'][1, 10:26])), 1e-7)
