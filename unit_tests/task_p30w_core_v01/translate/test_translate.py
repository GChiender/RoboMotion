import unittest
import numpy as np
from core_v01 import translate as b


class Translate(unittest.TestCase):
    def test_sign_scaling_and_clip(self):
        u = np.array([[-1.,0,0],[1,-.05,0],[0,.82,0]])
        scaled, limited = b.convert(u)
        np.testing.assert_allclose(scaled, [[-.7,0,0],[1,-.02,0],[0,.328,0]])
        np.testing.assert_allclose(limited, [[-.7,0,0],[1,-.02,0],[0,.30,0]])

    def test_windows(self):
        r, _ = b.lateral()
        spans = b.pulses(r['cmd'])
        self.assertEqual(len(spans),8)
        a, _ = b.cut(r,spans,1)
        self.assertTrue((a['cmd_ns']<=a['board_ns']).all())
        self.assertAlmostEqual(a['u'][:,1].max(),.30)
        self.assertGreater(a['scaled'][:,1].max(),.32)
        a, _ = b.cut(r,spans,6)
        self.assertTrue(np.any(a['u'][:,0]>0))
        self.assertTrue(np.any(a['u'][:,1]<0))
        self.assertLess(a['board_ns'][-1],r['cmd_t'][spans[7][0]])
        t = r['raw_imu_send_ns']
        idx = t.searchsorted(a['onset_ns'])
        with self.assertRaisesRegex(ValueError,'imu'):
            b.cut(dict(r,raw_imu_send_ns=np.delete(t,[idx,idx+1])),spans,6)
