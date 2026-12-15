import unittest
import numpy as np
from s2r_margin.rebuild_cut import validate,exact


class TestHandoff(unittest.TestCase):
    def setUp(self):
        self.d=dict(at=np.array(1000),imu=np.zeros((20,10)),state=np.zeros((20,16,7)),target=np.zeros((20,16,6)))
        for k in ('imu','state','target'):self.d[k+'_board_ns']=np.arange(980,1000)

    def test_base(self):
        self.assertTrue(validate(self.d))

    def test_extra(self):
        self.assertFalse(validate(dict(self.d,real=np.zeros(10))))

    def test_embedded_latest(self):
        self.d['imu_board_ns'][-1]=1000
        self.assertFalse(validate(self.d))

    def test_badstate(self):
        self.assertFalse(validate(dict(self.d,state=np.zeros((20,15,7)))))

    def test_unordered(self):
        self.d['target_board_ns'][0]+=1
        self.assertFalse(validate(self.d))

    def test_voltage(self):
        self.d['target'][0,7,1]=np.nan
        self.assertFalse(validate(self.d))

    def test_ok(self):
        self.assertTrue(exact(np.ones(10),np.ones(10)))

    def test_tolerance(self):
        self.assertFalse(exact(np.ones(10),np.ones(10)+1.e-15))

    def test_sign(self):
        self.assertFalse(exact(np.zeros(1),-np.zeros(1)))

    def test_dtype(self):
        self.assertFalse(exact(np.ones(10),np.ones(10,dtype=np.float32)))

    def test_short(self):
        self.assertFalse(exact(np.ones((10,3)),np.ones((1,3))))

    def test_stale_imu(self):
        self.d['imu_board_ns']-=10_000_000
        self.assertFalse(validate(self.d))

    def test_stale_state(self):
        self.d['state_board_ns']-=4_000_000
        self.assertFalse(validate(self.d))

    def test_stale_mit(self):
        self.d['target_board_ns']-=4_000_000
        self.assertFalse(validate(self.d))

    def test_limits(self):
        for tag,limit in [('target',4),('state',4),('imu',10)]:
            self.d[tag+'_board_ns']-=limit*1_000_000-1
        self.assertTrue(validate(self.d))
