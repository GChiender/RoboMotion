import unittest
import numpy as np
from measure import straight,sim
from firm_landing import Firm
from core_v01.controller import Q_STAND, targets
from bilateral import BothWays,Side,failures,diagnose
from symmetric import positions,rates,mit,AXIAL,POLAR

class Reflection(unittest.TestCase):
    def test_involution_and_signs(self):
        q=Q_STAND+np.arange(16)*.001
        dq=np.arange(16)*.01
        u=targets(q,1.)
        u[:4,1]=.12;u[:4,2]=.25
        np.testing.assert_allclose(positions(positions(q)),q,rtol=0,atol=1e-15)
        np.testing.assert_equal(rates(rates(dq)),dq)
        np.testing.assert_allclose(mit(mit(u)),u,rtol=0,atol=1e-15)
        np.testing.assert_equal(mit(u)[:,3:],u[:,3:])
        np.testing.assert_equal(AXIAL,-POLAR)
        self.assertEqual(mit(u)[0,2],-.25)

    def test_preserve_right_trace_and_refuse_sign_change(self):
        self.assertEqual(straight(cls=Firm),straight(cls=BothWays))
        c=BothWays()
        a=np.zeros(3),np.array([0.,0.,-1.]),Q_STAND,np.zeros(16)
        c.step(*a,(0,0,1.3))
        self.assertAlmostEqual(c.velocity[2],.1)
        self.assertEqual(c.command_ref,1.3)
        for cmd in [(0.,0.,-1.3),(.3,0.,1.3),(0.,0.,np.nan),(1.,)]:
            with self.assertRaises(ValueError):
                c.step(*a,cmd)
        c.reset()
        self.assertEqual(c.direction,0)
        c.step(*a,(0.,0.,-1.3))
        self.assertEqual(c.command_ref,-1.3)

    def test_diagnostics_can_reproduce_tipping(self):
        test=failures()
        self.assertEqual(len(test),6)
        q=next(q for q in test if q[1]==.9 and q[3]==181)
        r=diagnose((Firm,q,None))
        self.assertIn('invalid mode',r['exception'])
        self.assertGreater(r['tilt_deg'],45)
        self.assertLess(r['finished'],r['intended'])

class PhaseReturn(unittest.TestCase):
    def test_failed_starts_recover_without_consuming_a_command(self):
        from native_return import Native
        from left_entry import cls
        for k in failures():
            expected=straight(k,cls('transit+clock+roll'))
            d=straight(k,Native)
            with self.subTest(k=k):
                self.assertEqual(expected,d)
                self.assertEqual((d['ref_change'],d['quiet500'],d['clips'],d['wheel'],d['pre']),(0.,1,0,0,0))
                self.assertGreater(d['cycle_wz'],1.3)
    def test_raw_right_is_not_affected_by_the_new_left_return(self):
        from native_return import Native
        self.assertEqual(straight(cls=Firm),straight(cls=Native))
    def test_measured_secondary_windows_have_no_reversal(self):
        from bilateral import grid_for
        selected=set(grid_for('unused'))
        self.assertEqual(len(selected),360)
        for lab in ['seam','expanded','left_hold']:
            self.assertTrue(selected.isdisjoint(grid_for(lab)))

class StrongTurn(unittest.TestCase):
    def test_high_gyro_requires_actual_rate_and_zero_accepted(self):
        from sensed_return import outstanding
        self.assertTrue(outstanding(0.,.75))
        for v,w in [(0.,.72),(.1,.98),(0.,-.85),(0.,.0)]:
            self.assertFalse(outstanding(v,w))
        with self.assertRaises(ValueError):
            outstanding(float('nan'),.91)

    def test_real_pre_target_must_have_room_before_final_mix(self):
        from sensed_return import Sensed
        from motion_entry import Moving
        k=('step',.5,1.3,165,13,1,150)
        old=straight(k,Moving)
        self.assertEqual(old['pre'],1)
        new=straight(k,Sensed)
        self.assertEqual((new['quiet500'],new['pre'],new['wheel'],new['clips'],new['ref_change']),(1,0,0,0,0))
    def test_native_controls_remain_for_unaffected_phases(self):
        from sensed_return import Sensed
        from native_return import Native
        for k in [('step',.9,1.3,181,8,1,150),('step',.9,-1.3,150,2,1,150)]:
            self.assertEqual(straight(k,Sensed),straight(k,Native))
    def test_recover_high_gyro_cases(self):
        from sensed_return import Sensed
        from left_static import past
        for k in past():
            with self.subTest(k=k):
                d=straight(k,Sensed)
                self.assertEqual((d['quiet500'],d['pre'],d['wheel'],d['clips'],d['ref_change']),(1,0,0,0,0))
