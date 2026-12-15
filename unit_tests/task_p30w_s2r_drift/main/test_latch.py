import unittest
from s2r_drift.latch import Track


def warm(bias=.06,stationary=30):
    m=Track()
    for t in range(-1000,0,20):
        m.step(t,t>=-20*stationary,[bias,0],True)
    return m


class Recheck(unittest.TestCase):
    def test_stays_armed(self):
        m=warm()
        for t in range(0,400,20):value=m.step(t,t==0,[.16,0],True)
        self.assertEqual(value,'inertial_motion')

    def test_bias(self):
        m=warm()
        for t in range(0,2000,20):self.assertIsNone(m.step(t,True,[.06,0],True))

    def test_not_enough(self):
        m=warm(stationary=19)
        self.assertEqual(m.step(0,True,[.06,0],True),'imu_unready')

    def test_bias_too_high(self):
        m=warm(.101)
        self.assertEqual(m.step(0,True,[.101,0],True),'imu_unready')

    def test_release(self):
        m=warm()
        for t in range(0,600,20):self.assertIsNone(m.step(t,t==0,[.16,0],t!=300))

    def test_without_anchor(self):
        m=warm()
        for t in range(0,600,20):self.assertIsNone(m.step(t,False,[.16,0],True))
