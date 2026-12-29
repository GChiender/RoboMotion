"""Hold the angle and raw-rate experiments to their own contracts."""

import unittest
import numpy as np
from measure import straight, ROOT, angle
from settled_spin import paired
from pressure import RawTurn, coherent
from time_band import trial, problem


class AngleWitness(unittest.TestCase):
    def test_late_drift_and_original_rebound(self):
        for m in (108, 174, 175):
            with self.subTest(ticks=m):
                d = trial(("angle", 0.9, 1.3, 150, m), *paired())
                self.assertFalse(problem(d))
                if m == 175:
                    self.assertLess(abs(d["tail_deg"]), 1.0)

    def test_deadline_is_not_the_angle_contract(self):
        k = (0.9, -1.3, 150, 50)
        a = angle(("timed", *k), *paired())
        b = trial(("both", *k), *paired())
        self.assertEqual(a["status"], "deadline")
        self.assertEqual(a["active_s"], 1.0)
        self.assertLess(a["end_deg"], a["target_deg"] - 27)
        self.assertFalse(problem(b))
        self.assertGreater(b["active_s"], 1.0)
        self.assertLess(b["deadline_deg"], b["target_deg"])
        self.assertLess(abs(b["first_request_deg"] - b["first_deg"]), 2.0)

    def test_cancel_fault_and_no_auto_resume(self):
        ok = np.array([0.0, 0.0, -1.0])
        v = np.zeros(3)
        for fault in ["cancel", "missing", "tilt", "timeout", "nonfinite"]:
            _, start = paired()
            p = start(1.0)
            if fault == "missing":
                self.assertGreater(p.next(v, ok), 0)
                self.assertEqual(p.next(v, ok), 0)
            elif fault == "tilt":
                self.assertEqual(p.next(v, -ok), 0)
            elif fault == "timeout":
                p.ticks = p.timeout
                self.assertEqual(p.next(v, ok), 0)
            elif fault == "nonfinite":
                self.assertEqual(p.next([np.nan, 0, 0], ok), 0)
            else:
                self.assertEqual(p.next(v, ok, cancel=True), 0)
            self.assertNotEqual(p.status, "running")
            self.assertEqual(p.next(v, ok), 0)

    def test_only_feedback_and_no_interepisode_leak(self):
        cls, plan = paired()
        other, make = paired()
        self.assertIsNot(cls(), other())
        self.assertIs(plan(1.0).controller, cls())
        self.assertIs(make(-1.0).controller, other())
        for bad in (np.nan, 0.0, np.inf):
            with self.assertRaises(ValueError):
                plan(bad)
        w = np.zeros(3)
        d = np.array([0.0, 0.0, -1.0])
        for cmd in ((0.0, 0.0, 1.301), (0.1, 0.0, 0.2), (0.0, 0.0, np.inf)):
            with self.assertRaises(ValueError):
                cls().step(w, d, np.zeros(16), np.zeros(16), cmd)


class PressureWitness(unittest.TestCase):
    def test_motion_margin(self):
        self.assertTrue(coherent(0.8, [0.05, 0.07, -1.14]))
        self.assertFalse(coherent(0.8, [0.13, 0.42, -0.96]))
        self.assertFalse(coherent(0.8, [0.0, 0.0, -1.31]))
        self.assertFalse(coherent(0.8, [0.0, 0.0, 1.01]))

    def test_raw_without_retiming(self):
        d = straight(cls=RawTurn)
        self.assertEqual(
            (d["clips"], d["pre"], d["wheel"], d["ref_change"], d["quiet500"]),
            (0, 0, 0, 0, 1),
        )
        self.assertLess(d["cycle_rl_n"], 1589.07)
        self.assertLess(d["cycle_rl_20n"], 585.43)
        self.assertLess(d["peak_xy"], 0.146)
        self.assertGreater(d["cycle_wz"], 1.3)

    def test_distinct_support_restarts(self):
        for n, g, r, mu in [
            (161, 2, 1.3, 0.9),
            (160, 3, 1.3, 0.9),
            (170, 5, -1.3, 0.9),
            (171, 5, -1.3, 0.9),
            (169, 5, -1.3, 0.5),
            (161, 10, -1.3, 0.9),
            (153, 24, -1.3, 0.9),
            (151, 27, -1.3, 0.9),
        ]:
            with self.subTest(n=n, g=g, mu=mu):
                d = straight(("step", mu, r, n, g, 1, 150), RawTurn)
                self.assertEqual(
                    (d["quiet500"], d["clips"], d["pre"], d["wheel"], d["ref_change"]),
                    (1, 0, 0, 0, 0),
                )

    def test_original_fir_keeps_single_representation_ulp(self):
        from measure import schedule
        from core_v03.controller import YAW_CAP

        k = ("smooth", 0.9, -1.3, 250, 16, 1, 250)
        a, b, _ = schedule(k[0], *k[2:])
        self.assertEqual(max(abs(np.r_[a, b])), np.nextafter(YAW_CAP, np.inf))
        d = straight(k, RawTurn)
        self.assertEqual(
            (d["ref_change"], d["clips"], d["pre"], d["wheel"], d["quiet500"]),
            (0, 0, 0, 0, 1),
        )
        for z in (
            np.nextafter(np.nextafter(YAW_CAP, np.inf), np.inf),
            1.301,
            -1.301,
            np.inf,
        ):
            with self.assertRaises(ValueError):
                RawTurn().step(
                    np.zeros(3),
                    np.array([0, 0, -1.0]),
                    np.zeros(16),
                    np.zeros(16),
                    (0.0, 0.0, z),
                )

class BalanceAndImpact(unittest.TestCase):
    def test_match_raw_480ms_and_whole_cycle(self):
        from load_return import Landed
        d=straight(cls=Landed)
        self.assertLess(d['rl_early'],837.84)
        self.assertLess(d['cycle_rl_n'],1589.07)
        self.assertLess(d['cycle_rl_20n'],585.43)
        self.assertLess(abs(d['error']),1.926)
        self.assertLess(d['peak_xy'],.14636)
        self.assertEqual((d['quiet500'],d['clips'],d['wheel'],d['pre'],d['ref_change']),(1,0,0,0,0))
        self.assertGreater(d['cycle_wz'],1.3)
    def test_stand_is_not_inferred_from_velocity_zero(self):
        from load_return import reliability
        from core_v03.controller import Q_STAND
        q=Q_STAND.copy()
        g=np.array([0.,0.,-1.])
        dq=np.zeros(16)
        self.assertAlmostEqual(reliability(np.zeros(3),g,q,dq),1.)
        self.assertAlmostEqual(reliability(np.array([0.,.2,0.]),g,q,dq),0.)
        dq[-4:]=4.
        self.assertAlmostEqual(reliability(np.zeros(3),g,q,dq),0.)

class LoadWindow(unittest.TestCase):
    def test_critical_instant_average_and_integrated_load(self):
        from firm_landing import Firm
        from measure import sim
        from unittest.mock import patch
        values=[]
        class Capture(sim.Recorder):
            def finish(self):
                data=super().finish()
                values.append(data)
                return data
        with patch.object(sim,'Recorder',Capture):
            r=straight(cls=Firm)
        raw,=values
        f=raw['normal'][152*40:176*40,2]
        self.assertLess(f.max(),837.8331)
        self.assertLess(np.max(np.convolve(f,np.ones(40)/40,'valid')),307.83)
        self.assertLess(np.sum(f)*.0005,91.705)
        self.assertLess(r['cycle_rl_n'],1589.07)
        self.assertLess(r['cycle_rl_20n'],585.43)
        self.assertEqual((r['quiet500'],r['ref_change'],r['wheel'],r['pre'],r['clips']),(1,0,0,0,0))
    def test_support_overlap_and_rotating_wheels(self):
        from firm_landing import Firm
        for mu,n,g in ((.5,168,5),(.9,153,43),(.9,161,27),(.9,160,26),(.9,170,5)):
            with self.subTest(mu=mu,n=n,g=g):
                r=straight(('step',mu,-1.3,n,g,1,150),Firm)
                self.assertEqual((r['quiet500'],r['ref_change'],r['wheel'],r['pre'],r['clips']),(1,0,0,0,0))
                self.assertLess(abs(r['error']),7.8)
