import unittest
import numpy as np

from turn_summary import brake, scrub, first_motion


class Edges(unittest.TestCase):
    def setUp(self):
        self.t=np.arange(0,1_300_000_001,5_000_000,dtype=np.int64)
        self.y=np.minimum(self.t*1.e-8,5.)
        self.r=np.where(self.t<500_000_000,.18,0.)

    def test_brake_and_bias(self):
        s=brake(self.t,self.y,self.r+.04,200_000_000,.04)
        self.assertTrue(s['tail_still'])
        self.assertEqual(s['first_quiet_ms'],300.)
        self.assertEqual(s['confirmation_ms'],800.)
        self.assertEqual(s['tail_minus_zero_deg'],3.)
        self.assertEqual(s['tail_deg'],5.)
        self.assertEqual(s['peak_deg'],5.)

    def test_left_censored_motion_and_gaps(self):
        self.assertIsNone(first_motion(self.t,self.r,100_000_000,1,0.))
        self.r[40:]=0.
        self.r[52:54]=.2
        self.r[62:66]=.2
        self.assertEqual(first_motion(self.t,self.r,250_000_000,1,0.),[55.,60.])
        for x in [np.delete(self.t,slice(22,28)),self.t[:60]]:
            with self.assertRaises(ValueError):
                brake(x,self.y[:len(x)],self.r[:len(x)],200_000_000,0.)

    def test_bad_tail_must_be_retained(self):
        self.r[-1]=.1
        s=brake(self.t,self.y,self.r,200_000_000,0.)
        self.assertFalse(s['tail_still'])
        self.assertEqual(s['first_quiet_ms'],300.)
        self.r[110:]=.2
        self.assertIsNone(brake(self.t,self.y,self.r,200_000_000,0.)['first_quiet_ms'])

    def test_masked_copy(self):
        data=dict(warm=1,ticks=np.arange(10),real={},meta={},reference={},aux={},t=np.arange(200))
        data.update(dict.fromkeys('mode yaw order t0 end state_time imu_time initial pre_t pre_u'.split()))
        for k in ['q','dq','omega','gravity','prior','actual']:
            data[k]=np.zeros((10,5))
        masked=scrub(data)
        self.assertTrue(np.isfinite(data['q']).all())
        self.assertEqual(masked['q'][0,0],0.)
        for k in ['q','dq','omega','gravity','prior','actual']:
            self.assertTrue(np.isnan(masked[k][1:]).all())
        for k in ['real','meta','reference','aux','t']:
            self.assertNotIn(k,masked)
