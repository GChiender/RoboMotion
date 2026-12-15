"""Read-only verification of 72 development-only trajectories and timing queues."""
import csv
import json
import unittest

import numpy as np
from servo_grid import NATIVE, UNIFIED, TAGS, manifest, tc, inputs, MS, s, dyn, digest


def rows(p):
    with p.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def curves(root,n,k):
    with np.load(root/f'{n}-{k}.npz',allow_pickle=False) as f:
        return dict(f)


def info(root,n,k):
    return tc.read(root/f'{n}-{k}.json')


class Evidence(unittest.TestCase):
    def test_integrity(self):
        for root,card,size in ((NATIVE,inputs(),99),(UNIFIED,manifest(),50)):
            self.assertEqual(tc.read(root/'contract.json'),json.loads(json.dumps(card)))
            ix=tc.read(root/'index.json')
            self.assertFalse(ix['physical_transfer'] or ix['independent'])
            self.assertEqual(len(ix['files']),size)
            for name,sha in ix['files'].items():
                self.assertEqual(tc.sha(root/name),sha)

    def test_poses(self):
        for root,arms,table in [(NATIVE,s.ARMS,'逐次误差.csv'),(UNIFIED,TAGS,'相同时钟误差.csv')]:
            summary=rows(root/table)
            self.assertEqual(len(summary),len(tc.CASES)*len(arms))
            for n in tc.CASES:
                c=tc.load_case(n)
                with np.load(s.BASE/(n+'.npz')) as archive:
                    for k in arms:
                        rec=info(root,n,k)
                        self.assertEqual(rec['source_sha256'],c['meta']['native_sha256'])
                        self.assertFalse(rec['physical_transfer'] or rec['independent'])
                        self.assertEqual(rec['sha256'],tc.sha(root/f'{n}-{k}.npz'))
                        row=rec['summary']
                        self.assertEqual(row['trial_status'],'aborted')
                        self.assertIn({j:str(x) if x is not None else '' for j,x in row.items()},summary)
                        v=curves(root,n,k)
                        for key in ('imu_ns','state_ns','real_q','real_tilt','real_gyro_z','real_yaw','real_wheel'):
                            np.testing.assert_array_equal(archive[key],v[key])
                        t=v['imu_ns']
                        self.assertEqual(v['zero']+c['anchor'],c['bounds'][3])
                        tail=t>=t[-1]-500*MS
                        end=np.median(v['sim_yaw'][tail])-np.median(v['real_yaw'][tail])
                        self.assertAlmostEqual(end,row['end_error'])
                        self.assertAlmostEqual(np.sign(row['real_end'])*end,row['at_zero']-row['extra_return'])
                        self.assertAlmostEqual(row['at_zero'],np.sign(row['real_end'])*np.interp(
                            v['zero'],t,v['sim_yaw']-v['real_yaw']))
                        for sig,key in [('yaw','yaw_rmse'),('wheel','wheel_rmse'),('q','leg_rmse'),
                                        ('gyro_z','gyro_z_rmse'),('tilt','tilt_rmse')]:
                            err=v['sim_'+sig]-v['real_'+sig]
                            self.assertAlmostEqual(np.sqrt(np.mean(err**2)),row[key])
                            if sig in ('wheel','q'):
                                axes=[j for j in dyn.JOINTS if ('foot' in j)==(sig=='wheel')]
                                metric='dq_rmse_rad_s' if sig=='wheel' else 'q_rmse_rad'
                                numbers=rec['metrics']['details']['by_joint']
                                np.testing.assert_allclose(np.sqrt(np.mean(err**2,axis=0)),
                                    [numbers[j][metric] for j in axes],rtol=0,atol=1.e-10)

    def test_queues(self):
        for n in tc.CASES:
            c=tc.load_case(n)
            ref=curves(UNIFIED,n,'base')['t']
            for tag in TAGS:
                v=curves(UNIFIED,n,tag)
                np.testing.assert_array_equal(v['t'],ref)
                self.assertEqual(digest([ref]),info(UNIFIED,n,tag)['summary']['clock_sha256'])
                lag=6000000 if tag.endswith('lag') else 4500000 if tag.endswith('mid') else 0
                d=np.tile([4000000,0,0,lag],4)
                np.testing.assert_array_equal(v['on'],v['stamps'][:,None]+d)
                np.testing.assert_array_equal(v['cmd_order'],c['order'])
                raw=v['cmd'][:,np.argsort(c['order'])]
                if tag.startswith('half'):
                    raw[:,3::4,4]*=.5
                np.testing.assert_array_equal(raw,v['model_mit'][-len(raw):])
                self.assertLessEqual(v['stamps'][0]+max(d),ref[0])
                for j in range(16):
                    idx=v['source'][:,j]
                    self.assertTrue((idx>=0).all())
                    self.assertTrue((v['on'][idx,j]<=ref).all())
                    more=idx+1<len(v['on'])
                    self.assertTrue((v['on'][idx[more]+1,j]>ref[more]).all())

    def test_ablation(self):
        phases=rows(NATIVE/'分段接触与做功.csv')
        self.assertEqual(len(phases),4*12*7*4)
        for n in tc.CASES:
            c=tc.load_case(n)
            base=curves(NATIVE,n,'base')
            a=info(NATIVE,n,'base')
            self.assertEqual(a['full_sha256'],info(NATIVE,n,'floor')['full_sha256'])
            for k in s.ARMS:
                v=curves(NATIVE,n,k)
                stamp=v['contact_ns']
                self.assertTrue(np.all(np.diff(stamp)==5*MS))
                f=v['forces']
                self.assertTrue(np.all(np.isfinite(f)))
                self.assertTrue(np.all(f[:,2:]>=-1.e-10))
                self.assertTrue(np.all(f[:,6:10]<=f[:,2:6]*f[:,0,None]+1.e-6))
                expected=np.full(len(stamp),.7)
                if k=='mu':
                    expected[:]=.5
                if k=='mu_stop':
                    expected[stamp>=v['zero']]=.5
                np.testing.assert_array_equal(f[:,0],expected)
                if k.endswith('_stop'):
                    self.assertEqual(a['state_prefix_sha256'],info(NATIVE,n,k)['state_prefix_sha256'])
                    cutoff=c['stand']-c['anchor'] if k=='half_stop' else v['zero']
                    for sig,clock in [('sim_q','state_ns'),('sim_wheel','state_ns'),('forces','contact_ns'),
                                      ('sim_yaw','imu_ns'),('raw','ticks'),('applied','ticks')]:
                        mask=v[clock]<cutoff
                        np.testing.assert_array_equal(v[sig][mask],base[sig][mask])
                if k in ('base','floor'):
                    for key in v:
                        np.testing.assert_array_equal(v[key],base[key])
                for row in phases:
                    if row['case']==n and row['arm']==k:
                        self.assertEqual(row['p95_util']=='',int(row['active_n'])==0)
                        self.assertGreaterEqual(float(row['passive_loss_J']),0.)


if __name__=='__main__':
    unittest.main(verbosity=2)
