import unittest
import numpy as np

from s2r_jointpatrol import turn_clock as tc


class TestGyro(unittest.TestCase):
    def test_future_in_rounding_gap_excluded(self):
        stamps = np.array([97, 101]) * 1000000
        self.assertEqual(tc.asof(stamps, 100000000), 0)

    def test_already_sent(self):
        self.assertEqual(tc.asof(np.array([51, 71, 91]), 71), 1)

    def test_no_past_or_stale_or_nonmonotone(self):
        for t, q in [([2, 3], 1), ([2, 3], 11_000_000), ([1, 1], 2)]:
            with self.assertRaises(ValueError):
                tc.asof(np.array(t), q)

    def test_nan_rejected(self):
        with self.assertRaises(ValueError):
            tc.apply(np.zeros(22), [0., np.nan, .1])

    def test_angular_rate_only(self):
        v = np.arange(22, dtype=float)
        old = tc.apply(v, np.ones(3))
        np.testing.assert_array_equal(old, [3, 4, 5])
        np.testing.assert_array_equal(v, np.r_[0, 1, 2, 1, 1, 1, np.arange(6, 22)])


class TestBrake(unittest.TestCase):
    def setUp(self):
        self.log = tc.Brake(10_000_000)
        self.move = np.zeros((4, 6))
        self.move[:, 4] = 3.
        self.stop = np.zeros((4, 6))
        self.stop[:, 4] = 5.

    def test_no_initial_event(self):
        self.log.push(0, self.stop)
        self.assertFalse(self.log.count)

    def test_four_axes_and_zero_target_required(self):
        for col in (1, 4):
            sample = self.stop.copy()
            sample[2, col] += 1
            self.log.push(1+2*col, self.move)
            self.log.push(2+2*col, sample)
        self.assertEqual(self.log.count, 0)

    def test_only_once(self):
        self.log.push(0, self.move)
        self.log.push(1, self.stop)
        self.log.push(2, self.stop)
        self.assertIsNone(self.log.poll(100_000_000))
        self.assertEqual(self.log.poll(100_500_000), (1, 1, 100_000_001))
        self.assertIsNone(self.log.poll(101_000_000))

    def test_bad_clock_or_gap(self):
        self.log.push(0, self.move)
        for when in (0, 11_000_000):
            with self.assertRaises(ValueError):
                self.log.push(when, self.stop)

    def test_late_detection_rejected(self):
        self.log.push(0, self.move)
        self.log.push(5, self.stop)
        with self.assertRaises(ValueError):
            self.log.poll(101_000_005)


class TestDelivery(unittest.TestCase):
    def test_reserved_transport(self):
        stamps = np.array([94000000, 99950000, 104950000])
        self.assertEqual(tc.asof(stamps, 100000000), 1)
        self.assertEqual(tc.asof(stamps, 100000000, 5000000), 0)

    def test_stale_includes_latency(self):
        with self.assertRaises(ValueError):
            tc.asof(np.array([89000000, 99950000]), 100000000, 5000000)


class TestPrefix(unittest.TestCase):
    def test_only_logged_gyro_samples_survive(self):
        t = np.arange(7, dtype=np.int64)*1_000_000
        w = np.arange(21, dtype=float).reshape(7, 3)
        times, rates = tc.restrict(t, w, np.array([1_000_000, 4_000_000]))
        self.assertEqual(len(times), 5)
        np.testing.assert_array_equal(rates[[1, 4]], w[[1, 4]])
        self.assertTrue(np.isnan(rates[[0, 2, 3]]).all())
        self.assertTrue(np.isfinite(w).all())

    def test_no_change_before_new_sensor_read(self):
        from s2r_jointpatrol.turn_score import prefix
        baseline = dict(history=np.zeros((160, 42)), mit=np.zeros((8, 16, 6)))
        candidate = dict(history=baseline['history'].copy(), mit=baseline['mit'].copy(),
                         tick=np.arange(8)*tc.MS*10, sensor=np.array([[60, 56, 50]]),
                         readings=np.array([[0., 0., 0., 1., 2., 3.]]),
                         events=np.array([[1, 0, 0, 10*tc.MS]]))
        candidate['history'][20, 7:10] = [1., 2., 3.]
        candidate['mit'][3, 0, 0] = 1.
        self.assertEqual(prefix(baseline, candidate, 0, 0), 20.)
        candidate['history'][19, 0] = 0.001
        with self.assertRaises(AssertionError):
            prefix(baseline, candidate, 0, 0)

    def test_no_policy_response_before_new_read(self):
        from s2r_jointpatrol.turn_score import prefix
        baseline = dict(history=np.zeros((160, 42)), mit=np.zeros((8, 16, 6)))
        candidate = dict(history=baseline['history'].copy(), mit=baseline['mit'].copy(),
                         tick=np.arange(8)*tc.MS*10, sensor=np.array([[20, 16, 10]]),
                         readings=np.array([[0., 0., 0., 1., 2., 3.]]),
                         events=np.array([[1, 0, 0, 10*tc.MS]]))
        candidate['history'][20, 7:10] = [1., 2., 3.]
        candidate['mit'][1, 0, 0] = 1.
        with self.assertRaises(ValueError):
            prefix(baseline, candidate, 0, 0)
