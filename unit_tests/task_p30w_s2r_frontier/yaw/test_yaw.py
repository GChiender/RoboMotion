import unittest
import numpy as np
from s2r_frontier import yaw_patch as y


class ForecastTest(unittest.TestCase):
    def test_first_leg_position_only(self):
        u=np.zeros((16,6))
        bank=np.ones((5,12))*.1
        out=y.correct(u,0,bank)
        self.assertEqual(out[0,0],.1)
        np.testing.assert_array_equal(out[12:],u[12:])
        np.testing.assert_array_equal(out[:,1:],u[:,1:])
        self.assertEqual(u[0,0],0)

    def test_after_100_ms(self):
        u=np.ones((16,6))
        np.testing.assert_array_equal(y.correct(u,5,np.ones((5,12))),u)

    def test_negative_index(self):
        with self.assertRaises(ValueError):y.correct(np.ones((16,6)),-1,np.ones((5,12)))

    def test_width(self):
        with self.assertRaises(ValueError):y.correct(np.ones((16,6)),0,np.ones((5,16)))

    def test_nan(self):
        with self.assertRaises(ValueError):y.correct(np.ones((16,6)),0,np.full((5,12),np.nan))

    def test_no_same_segment(self):
        with self.assertRaises(ValueError):y.transfer(1,.3,{1:np.zeros((5,12))},'full')

    def test_reverse_fold(self):
        bank={1:np.ones((5,12)),2:np.ones((5,12))*2}
        self.assertEqual(y.transfer(4,-.2,bank,'wrong')[0,0],1)

    def test_hip_only(self):
        u=np.ones((5,12));bank={3:u,4:u*2}
        out=y.transfer(1,.3,bank,'hip')
        self.assertEqual(out[0,0],1)
        self.assertEqual(out[0,4],0)
        np.testing.assert_array_equal(bank[3],np.ones((5,12)))

    def test_indeterminate_sign(self):
        with self.assertRaises(ValueError):y.transfer(3,.01,{1:np.ones((5,12))},'full')

    def test_simultaneous_imu_rejected(self):
        h={'imu_board_ns':np.arange(20),'state_board_ns':np.arange(20),'target_board_ns':np.arange(20)}
        with self.assertRaises(ValueError):y.check(h,19)

    def test_integral_units(self):
        u=np.zeros((400,4,5));u[:120,0,2]=50
        val=y.impulse(u,60)
        self.assertAlmostEqual(val[0,2],3.)
        self.assertEqual(val[1].sum(),0.)

    def test_half_sample_integral(self):
        u=np.ones((400,4,5))
        self.assertAlmostEqual(y.impulse(u,5.25)[0,0],.00525)

    def test_outside_horizon(self):
        with self.assertRaises(ValueError):y.impulse(np.zeros((400,4,5)),200.1)

    def test_no_loaded_contact(self):
        self.assertIsNone(y.first_loaded(np.zeros(400)))

    def test_first_two_ms_average(self):
        force=np.zeros(400);force[:4]=[0,0,0,140]
        self.assertEqual(y.first_loaded(force),2.)

    def test_weak_impulse(self):
        force=np.zeros(400);force[0]=139
        self.assertIsNone(y.first_loaded(force))

    def test_pure_torsion_budget(self):
        self.assertAlmostEqual(y.budget(1,.0225,.7),.01575)

    def test_bad_load(self):
        with self.assertRaises(ValueError):y.budget(-1,.0225,.7)
