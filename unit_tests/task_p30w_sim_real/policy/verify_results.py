"""Explicit readback of the SR11 artifacts. Uses local development files only."""
import csv
import unittest

import numpy as np

from turn_cases import read, OUT, ARCHIVE, CASES, sha, load_case
from turn_summary import contract, TYPES
from prior_phase import choose, shifted, predict

ROOT=OUT/'闭环复算'
PRIOR=OUT/'静立选择'


class Results(unittest.TestCase):
    def test_integrity(self):
        ix=read(ROOT/'index.json')
        self.assertFalse(ix['independent'] or ix['physical_transfer'])
        self.assertEqual(read(ROOT/'contract.json'),contract())
        for path,digest in ix['files'].items():
            self.assertEqual(sha(ROOT/path),digest)
        for table,size in [('转向误差',4),('切换与制动',4),('指令逐轴',2240),('闭环反馈',552)]:
            with (ROOT/(table+'.csv')).open(encoding='utf-8-sig') as stream:
                self.assertEqual(len(list(csv.DictReader(stream))),size)

    def test_decomposition_and_tail(self):
        for n in CASES:
            c=load_case(n)
            r=read(ROOT/(n+'.json'))
            self.assertTrue(r['verified_scrub'])
            self.assertEqual(r['trial_status'],'aborted')
            self.assertFalse(r['independent'] or r['physical_transfer'])
            with np.load(ROOT/(n+'.npz')) as v:
                t=v['imu_ns']
                z=int(v['zero_ns'])
                self.assertEqual(z+c['anchor'],c['aux']['stop']['se2_board_ns'])
                self.assertTrue(np.all(np.diff(t)>0))
                self.assertLessEqual(np.diff(t).max(),10_000_000)
                self.assertEqual(t[-1]+c['anchor'],c['end'])
                last=t>=t[-1]-500_000_000
                m=r['metrics']['summary']
                error=v['sim_yaw']-v['real_yaw']
                self.assertAlmostEqual(np.sqrt(np.mean(error**2)),m['yaw_rmse_deg'])
                self.assertAlmostEqual(np.median(v['sim_yaw'][last])-np.median(v['real_yaw'][last]),m['error_deg'])
                self.assertAlmostEqual(np.interp(z,t,error)+r['braking']['brake_delta_error_deg'],m['error_deg'])
                self.assertAlmostEqual(np.median(v['open_yaw'][last]),r['open_loop']['sim_end_deg'])
                self.assertTrue(r['issues'])
                self.assertTrue(np.all(v['imu_age_ns']>0) and np.all(v['state_age_ns']>0))
                with np.load(ARCHIVE/'curves'/c['reference']['curve']) as original:
                    for key in ['yaw','tilt','q','wheel']:
                        np.testing.assert_array_equal(v['open_'+key],original['sim_'+key])
                        np.testing.assert_array_equal(v['real_'+key],original['real_'+key])

    def test_sensor_alignment_and_command_scores(self):
        observed=chosen=total=0
        selection=read(PRIOR/'selection.json')['rows']
        alternative=read(PRIOR/'scores.json')
        self.assertEqual(sha(PRIOR/'selection.json'),alternative['selection_sha256'])
        for n in CASES:
            c=load_case(n)
            r=read(ROOT/(n+'.json'))
            self.assertEqual(choose(n),selection[n])
            self.assertLess(selection[n]['last_ns'],c['t0'])
            with np.load(ROOT/(n+'.npz')) as v:
                k=r['scored_ticks']
                total+=k
                self.assertEqual(v['tick_ns'].size,k)
                self.assertLessEqual(v['tick_ns'][-1]+c['anchor'],c['end'])
                np.testing.assert_array_equal(v['real_mit'],c['actual'][c['warm']:c['warm']+k])
                def count(data):
                    diff=abs(v['real_mit']-data)
                    return int(((diff[:,:12,0].max(1)<=1.e-6)&(diff[:,12:,1].max(1)<=1.e-5)).sum())
                for tag in TYPES:
                    data=v[tag+'_mit']
                    s=r['commands'][tag]['all']
                    self.assertEqual(count(data),s['within_numerical'])
                    diff=v['real_mit']-data
                    np.testing.assert_allclose(np.mean(np.c_[diff[:,:12,0],diff[:,12:,1]]**2,axis=0)**.5,s['axis_rmse'])
                observed+=count(v['one_mit'])
                x=count(predict(shifted(c,selection[n]['lag']),'one')[:k])
                self.assertEqual(x,alternative['rows'][n]['静立选择_one']['all']['within_numerical'])
                chosen+=x
        self.assertEqual((observed,chosen,total),(3049,4047,4196))


if __name__=='__main__':
    unittest.main(verbosity=2)
