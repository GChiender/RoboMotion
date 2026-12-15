from pathlib import Path
import unittest
import numpy as np
from s2r_cycle import transfer


class Transfer(unittest.TestCase):
    def test_wrong_axis_order(self):
        names = [f'axis_{i}' for i in range(16)]
        with self.assertRaisesRegex(ValueError, 'order'):
            transfer.validate(dict(joint_names=np.array(names[::-1])), names)

    def test_time_boundaries(self):
        t = np.array([0, 4_000_000], dtype=np.int64)
        h = np.array([0, 20_000_000], dtype=np.int64)
        order = np.arange(2)
        transfer.check_stream(t, h, order, 4)
        for args in ((t+[0, 1], h, order), (t, h+[0, 1], order),
                     (t, h, order[::-1]), (t.astype(float), h, order)):
            with self.assertRaises(ValueError):
                transfer.check_stream(*args, 4)

    def test_predictions_ignore_observations(self):
        t = np.arange(110, dtype=np.int64)*2_000_000
        w = {'raw_target_send_ns':t,
             'raw_target':np.ones((len(t),16,7)), 'q':np.zeros((len(t),16))}
        n = 16*len(transfer.f.LAGS)
        model = {'beta':np.eye(n,16), 'offset':np.zeros(16),
                 'center':np.zeros(n), 'scale':np.ones(n)}
        a = transfer.predict(w, t[-1:], {'single':model})
        w['q'][:] = 12345
        w['raw_target'][-2:] = 34.
        b = transfer.predict(w, t[-1:], {'single':model})
        np.testing.assert_array_equal(a['single'], np.ones((1,16)))
        np.testing.assert_array_equal(b['single'], a['single'])

    def test_modified_registration(self):
        with self.assertRaisesRegex(ValueError, 'hash changed'):
            transfer.checked(Path(__file__), transfer.FROZEN)

    def test_reporting_all_windows(self):
        result = transfer.verdict([16, 16, 0])
        self.assertEqual(result, '3 个模型与窗口组合中，1 个有轴超线。')
