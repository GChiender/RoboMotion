import numpy as np
import unittest
from s2r_visibility import brake_sim as sim,brake_score as score

class Comparison(unittest.TestCase):
    def test_review_cannot_choose(self):
        with self.assertRaises(ValueError):score.rank([dict(case='CL3')])
    def test_incomplete_cannot_choose(self):
        with self.assertRaises(ValueError):score.rank([])
    def test_reject_overfit(self):
        cases=[dict(case=k,mode=m,gyro=1.,wheel=1.,leg=1.,mit=1.)for k in sim.q.TRAIN for m in sim.PLANS]
        for r in cases:
            if r['mode']=='fixed5':r.update(leg=1.06,gyro=.1)
            if r['mode']=='median':r.update(gyro=.9)
        result,_=score.rank(cases)
        self.assertEqual(result,['median','fixed5'])
    def test_age(self):
        lag=np.array([8]*16)
        x,p=sim.schedule('distal_phase',lag,(7,4))
        self.assertEqual(p,(7,4))
        np.testing.assert_array_equal(x,[8]*12+[11]*4)
        with self.assertRaises(ValueError):sim.schedule('bad',lag,(7,4))
    def test_future_imu(self):
        r={k+'_board_ns':np.array([1,2,4])for k in ('imu','target','state','cmd')}
        with self.assertRaisesRegex(ValueError,'future'):sim.prefix(r,4,[])
