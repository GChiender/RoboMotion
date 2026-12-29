"""Failure paths for the offline recomputation of the spin and pressure evidence."""
import unittest
import numpy as np
from measure import ROOT,rows
from review import check_case,select,packet,load_trace,check_raw,report_preflight

class DataReview(unittest.TestCase):
    def test_rejects_missing_duplicate_nonfinite_forecast_and_motion(self):
        a=rows(ROOT/'balanced/sweep.csv')
        select(a,'mode mu r n m',[(r['mode'],r['mu'],r['r'],r['n'],r['m']) for r in a])
        with self.assertRaises(ValueError):
            select(a[:-1]+a[:1],'mode mu r n m',[(r['mode'],r['mu'],r['r'],r['n'],r['m']) for r in a])
        check_case(a[0])
        for change in (dict(error='NaN'),dict(short_error='2.00001'),dict(short_quiet='0'),dict(quiet500='0'),dict(cycle_psi_dot='1.3000001'),dict(cycle_wz='1.31'),dict(pre='1'),dict(clips='2'),dict(mit_hash='0'*64),dict(fast_prediction='15.3'),dict(fast_prediction='NaN'),dict(demand='inf'),dict(short_om='0.061'),dict(allocated='-3'),dict(active_s='-0.01')):
            with self.subTest(change=change),self.assertRaises(ValueError):
                check_case({**a[0],**change})
    def test_recompute_saved_result_including_gyro_stop_and_force(self):
        p=ROOT/'verified/decision_runs'
        r=next(r for r in rows(p/'compare.csv') if r['mode']=='both')
        d=load_trace(p/r['record'])
        packet(r,d)
        for k,idx,delta in (('request',-1,1e-9),('accepted',-8,.101),('body',(-17,5),2.0),('body',(-17,0),.05),('normal',(-1,2),2000),('yaw',-15,.3),('body',(600,7),.01),('mit',(120,12,1),20),('clips',(100,0),1)):
            copy=d[k].copy()
            copy[idx]+=delta
            with self.subTest(channel=k,idx=idx),self.assertRaises(ValueError):
                packet(r,{**d,k:copy})
    def test_raw_critical_refuses_mixed_references(self):
        base=rows(ROOT/'verified/pressure/prior.csv')[0]
        r=rows(ROOT/'verified/raw_fir/seam.csv')[0]
        check_raw(r,base)
        for change in (dict(pre_peak='15'),dict(gain_sha='b'*64),dict(accepted_sha='a'*64),dict(exceeds_rate='0'),dict(ref_change='1e-8'),dict(peak_xy='inf')):
            with self.subTest(delta=change),self.assertRaises(ValueError):
                check_raw({**r,**change},base)
    def test_preflight_preserves_exclusions(self):
        r=report_preflight()
        self.assertEqual(r['cross_mu_profiles'],161)
        self.assertEqual(r['disagreement_ticks'],888)
        self.assertEqual(r['updates'],0)
        self.assertFalse(r['allow_training'])

class DelayContrast(unittest.TestCase):
    def test_only_declared_motor_families_move(self):
        from delay_check import delays
        original=delays('nominal')
        np.testing.assert_equal(original,[4]*4+[0]*12)
        for j,kind in enumerate(('hip_late','thigh_late','calf_late','wheel_late')):
            expect=np.zeros(16);expect[j*4:j*4+4]=1.
            np.testing.assert_equal(delays(kind)-original,expect)
        np.testing.assert_equal(delays('all_4ms')-original,np.full(16,4.))
        with self.assertRaises(ValueError):
            delays('choose')
    def test_nominal_motion_matches_frozen_world(self):
        from delay_check import paired_mid,jobs
        item=jobs()[0]
        v=paired_mid(('nominal',item))
        self.assertEqual(v['status'],'ok')
        self.assertEqual(v['delta_deg'],0.)
        self.assertEqual(v['taps_equal'],1)
    def test_trajectory_includes_reversal_and_glide(self):
        from delay_check import paired_spin,spin_cases
        item=spin_cases()[0]
        r=paired_spin(('nominal',item))
        self.assertEqual(r['status'],'released')
        self.assertEqual(r['issue'],0)
        self.assertEqual(r['zero_ticks'],200)

class LandingReview(unittest.TestCase):
    def test_reread_impact_watches_other_feet_and_the_horizon(self):
        from review import impact_report
        r=impact_report()
        a=r['before'];b=r['firm']
        for k in ('left_rear_peak','left_rear_20ms','early_peak','early_20ms','early_ns','all_peak','all_20ms'):
            with self.subTest(k=k):self.assertLess(b[k],a[k])
        self.assertEqual(len(b['wheel_peaks']),4)
        self.assertGreater(r['intermediate']['early_peak'],a['early_peak'])
    def test_contrast_cannot_hide_changed_release(self):
        from contrast_report import signed_values
        from review import BASE,select
        mid=rows(BASE/'preflight/coupled.csv')
        nominal=select(mid,'case mode window mu',[(r['case'],r['mode'],r['window'],r['mu'])for r in mid])
        matches=rows(BASE/'timing_pairs/nominal.csv')
        ids=[('0','wheel','first')]
        sample=[r for r in matches if (r['case'],r['mode'],r['window'])==ids[0]]
        signed_values('nominal',sample,ids,nominal)
        for change in [{'minus_final':'1000'},{'plus_rate':'1.31'},{'issue':'1'},{'goal':'0'}]:
            with self.assertRaises(ValueError):
                signed_values('nominal',[{**sample[0],**change},*sample[1:]],ids,nominal)

class ExtraReview(unittest.TestCase):
    def test_raw_packet_continuity_and_impact_integral(self):
        from review import packet,load_trace,BASE
        data=load_trace(BASE/'firm/step_0.9_-1.3_150_2.npz')
        record=rows(BASE/'firm/overview.csv')[0]
        for k in ('first_rl_ns','first_rl_n','restart_480_ns','cycle_xy_m','end_xy_m','cycle_path_m','flight','longest'):
            with self.subTest(k=k),self.assertRaises(ValueError):
                packet({**record,k:float(record[k])+1},data)
