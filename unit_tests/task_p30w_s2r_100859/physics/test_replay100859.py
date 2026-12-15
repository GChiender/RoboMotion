import unittest
import numpy as np
import p30_pair as p

class TestPair(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d=dict(np.load(p.NPZ))
    def test_disjoint_and_no_future(self):
        first=p.cut(self.d,0)
        self.assertLess(first['t1'],p.cut(self.d,1)['t0'])
        self.assertLessEqual(first['t0'],self.d['turn_command_board_ns'][0,0]-200_000_000)
        other={**self.d, 'state':self.d['state'].copy()}
        other['state'][other['state_board_ns']>first['t0'],:,:3] += 0.05
        again=p.cut(other,0)
        for k,v in first['initial'].items():
            np.testing.assert_array_equal(v,again['initial'][k])
        self.assertEqual(first['u'].shape[1:],(16,6))
        np.testing.assert_array_equal(first['u'],again['u'])
    def test_invalid_inputs(self):
        for key in ('target_board_ns','imu_board_ns','state_board_ns','joint_names','state'):
            bad=self.d[key].copy()
            if key=='joint_names':
                bad[[0,1]]=bad[[1,0]]
            elif key=='state':
                bad[15000,3,6]=3
            else:
                idx=bad.searchsorted(self.d['turn_command_board_ns'][0,0])
                bad[idx]+=12_000_000
            with self.subTest(key=key),self.assertRaises(ValueError):
                p.cut({**self.d, key:bad},0)
    def test_unwrap(self):
        ang=np.arange(720.)*.5
        a=np.deg2rad(ang)/2
        q=np.column_stack([a*0,a*0,np.sin(a),np.cos(a)])
        np.testing.assert_allclose(p.yaw(q),ang,atol=1e-8)
