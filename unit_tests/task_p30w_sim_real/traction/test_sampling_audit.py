"""Offline SR12 lag sensitivity."""
import unittest
import numpy as np
import sampling_audit as sa
from sampling_audit import tc,MS

class Sampling(unittest.TestCase):
    def test_sp1_older_packet_strictly_before_tick(self):
        t=np.array([0,2,4,6,8])*MS
        ticks=np.array([4,7])*MS
        def rows(lag,stamps=t,ts=ticks,seq=[5,9]):
            return sa.packet_rows(stamps,ts,np.arange(1,10,2),np.array(seq),lag)
        self.assertEqual(rows(0).tolist(),[1,3])
        self.assertEqual(rows(1).tolist(),[0,2])
        self.assertEqual(rows(1,ts=np.array([4,12])*MS).tolist(),[0,3])
        for kw in [dict(lag=-1),dict(lag=2),dict(lag=0,seq=[3,9]),
                   dict(lag=1,ts=np.array([2,7])*MS),dict(lag=1,stamps=t[::-1]),
                   dict(lag=1,ts=np.array([4,12])*MS+[0,1])]:
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                rows(**kw)

    def test_sp2_inject_exactly_once(self):
        class Log:
            def step(self,walking,omega,gravity,q,dq,yaw,previous):
                return [q,dq,omega,gravity,previous]
        proxy=sa.Prime(Log(),2,(70,80))
        out=[proxy.step(True,10,20,i,4,0,5) for i in range(4)]
        self.assertEqual(out,[[0,4,10,20,5],[1,4,10,20,5],[70,80,10,20,5],[3,4,10,20,5]])

    def test_sp2_strict_prehistory_and_poison(self):
        c=tc.load_case(tc.CASES[1])
        _,w=tc.native(tc.SOURCE,c['name'])
        i,t0=c['warm'],c['t0']
        j=np.searchsorted(w['send_ns'],t0)-1
        clean,stamps,prior=sa.prepare(c,w,1)
        self.assertEqual(t0-stamps[i],2019500)
        self.assertEqual(clean['state_time'][i],t0)
        np.testing.assert_array_equal(stamps[i+1:],clean['state_time'][i+1:])
        for k,key in enumerate(('q','dq')):
            np.testing.assert_array_equal(prior[k],w[key][j,c['order']])
        for key in ['actual','prior','gyro','real','meta','aux','reference']:
            self.assertTrue(key not in clean or np.isnan(clean[key][i:]).all())
        card,bot=tc.plant()
        end=c['ticks'][i+9]
        commands,trace=sa.rollout(c,w,1,card,bot,end)
        measured=tc.predict(sa.prior_phase.shifted(c,1),'one')[0]
        np.testing.assert_array_equal(commands[0],measured)
        for key in ('q','dq','omega','gravity','prior','actual'):
            c[key][i:]=12345
        for key in ('q','dq'):
            w[key][j+1:]=np.nan
        repeat,sim=sa.rollout(c,w,1,card,bot,end)
        np.testing.assert_array_equal(commands,repeat)
        for key in trace:
            np.testing.assert_array_equal(trace[key],sim[key])
        self.assertIs(tc.Driver,sa.original_driver)

    def test_sp3_frozen_before_scoring(self):
        choices=sa.frozen()
        self.assertEqual([choices.get(n,{}).get('lag') for n in tc.CASES],[0,1,0,0])
        for row in choices.values():
            self.assertLess(row['last_ns'],row['t0_ns'])

    def test_sp3_reject_command_drift(self):
        name=tc.CASES[1]
        root=tc.OUT/'闭环复算'
        sr11=tc.read(root/(name+'.json'))
        record=dict(metrics=sr11['metrics'],braking=sr11['braking'],commands=sr11['commands']['sim'])
        with np.load(root/(name+'.npz'),allow_pickle=False) as f:
            arrays={'sim_mit':f['sim_mit']}
        sa.baseline(name,record,arrays)
        arrays['sim_mit'][0,0,0]+=1e-12
        with self.assertRaises(AssertionError):
            sa.baseline(name,record,arrays)

    def test_sp4_reject_time_or_trajectory_drift(self):
        name=tc.CASES[1]
        root=tc.OUT/'闭环复算'
        c=tc.load_case(name)
        sr11=tc.read(root/(name+'.json'))
        record=dict(lag=0,metrics=sr11['metrics'],braking=sr11['braking'],commands=sr11['commands']['sim'])
        with np.load(root/(name+'.npz'),allow_pickle=False) as f:
            arrays=dict(f)
        sa.validate_curves(c,arrays,record)
        for key in ('tick_ns','state_age_ns','sim_yaw','sim_wheel','real_mit'):
            with self.subTest(key=key),self.assertRaises((ValueError,AssertionError)):
                bad=arrays[key].copy()
                bad.flat[1]+=5
                sa.validate_curves(c,dict(arrays,**{key:bad}),record)

    def test_sp4_fixed_prior_counts_once_independent_of_order(self):
        s=dict(error_deg=2,yaw_rmse_deg=1,wheel_dq_rmse_rad_s=1)
        cases=[dict(case=n,lag=lag,selected=(lag==int(i==1)),issues=['trajectory'],
                    metrics={'summary':dict(s,error_deg=2+lag)},braking={'brake_delta_error_deg':1})
               for lag in (0,1) for i,n in enumerate(tc.CASES)]
        try:
            result=sa.aggregate(cases)
        except ValueError:
            result={}
        self.assertEqual(result.get('fixed_by_prefix',{}).get('mean_abs_terminal_deg'),2.25)
        with self.assertRaises(ValueError):
            sa.aggregate([cases[0]]+cases)
