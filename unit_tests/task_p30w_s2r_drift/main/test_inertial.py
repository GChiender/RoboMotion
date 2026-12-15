from s2r_drift.imu import Motion
import unittest


class Case(unittest.TestCase):
    def setUp(self):
        self.m=Motion()
        for t in range(0,380,20):self.assertIsNone(self.m.tick(t,True,[.05,0]))

    def test_equal(self):
        self.assertIsNone(self.m.tick(380,True,[.05,0]))

    def test_high(self):
        self.assertEqual(self.m.tick(380,True,[.050001,0]),'inertial_motion')

    def test_latch(self):
        self.m.tick(380,True,[.08,0])
        self.assertEqual(self.m.tick(400,False,[0,0]),'inertial_motion')

    def test_rest(self):
        self.assertIsNone(self.m.tick(380,False,[10.,0]))
        self.assertIsNone(self.m.tick(400,True,[1.,0]))

    def test_vector(self):
        self.assertEqual(self.m.tick(380,True,[.05,-.1]),'inertial_motion')

    def test_time(self):
        self.assertEqual(self.m.tick(400,True,[.05,0]),'imu_gap')

    def test_invalid(self):
        self.assertEqual(self.m.tick(380,True,[float('nan'),1]),'imu_invalid')

    def test_cancellation(self):
        self.assertIsNone(self.m.tick(380,True,[-.5,0]))
