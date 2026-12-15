"""Small deterministic clock, crossing, archive and convergence tests."""
import unittest
import numpy as np
import native_refine as m


class Clock(unittest.TestCase):
    def setUp(self):
        self.epoch=1797000000000000093
        self.stop=self.epoch+5000178
        self.t=self.epoch+np.array([-4000001,-3000000,71,76,1000000,3000000,4600000])
        self.u=np.zeros((len(self.t),16,6))
        self.u[1:,0,0]=1.0
        self.u[2:,1,0]=2.0
        self.u[2:,4,0]=3.0
        self.u[4:,8,0]=1.0
        self.u[-1:,12,0]=1.0
        self.expected=self.epoch+np.array([0,71,500000,1000000,1500000,2000000,2500000,
                                           3000000,3500000,4000000,4000071,4500000,5000000,5000178])
        self.ids=np.searchsorted(self.t,self.expected[:,None]-np.tile([4000000,0,0,0],4),'right')-1

    def test_large_epoch_exact_grid(self):
        g=m.clock(self.epoch,self.stop,self.t,self.u,500000)
        np.testing.assert_array_equal(g,self.expected)
        self.assertEqual(g.dtype,np.int64)
        m.verify_clock(g,self.ids,self.epoch,self.stop,self.t,self.u,500000)

    def test_missing_change_rejected(self):
        with self.assertRaises(ValueError):
            m.verify_clock(np.delete(self.expected,1),np.delete(self.ids,1,axis=0),
                           self.epoch,self.stop,self.t,self.u,500000)

    def test_bad_index_rejected(self):
        self.ids[2,0]+=1
        with self.assertRaises(ValueError):
            m.verify_clock(self.expected,self.ids,self.epoch,self.stop,self.t,self.u,500000)

    def test_no_prefix_rejected(self):
        with self.assertRaises(ValueError):
            m.clock(self.epoch,self.stop,self.t[1:],self.u[1:],500000)


class Boundaries(unittest.TestCase):
    def setUp(self):
        self.t=np.array([101,4999998,10000009],np.int64)

    def test_at_limit_and_one_above(self):
        r=m.crossing(self.t,np.array([1.,5.,5.+1.e-10]),5.)
        self.assertEqual(r,dict(status='observed',last_ok_ns=4999998,first_bad_ns=10000009))

    def test_censored(self):
        r=m.crossing(self.t,np.array([5.,2.,1.]),5.)
        self.assertEqual(r,dict(status='right_censored',last_ok_ns=10000009,first_bad_ns=None))
        r=m.crossing(self.t,np.array([6.,1.,2.]),5.)
        self.assertEqual(r,dict(status='left_censored',last_ok_ns=None,first_bad_ns=101))

    def test_missing(self):
        with self.assertRaises(ValueError):
            m.crossing(self.t,np.array([np.nan,4.,5.]),5.)

    def test_common_stop(self):
        rx=[m.crossing(self.t,np.array(a),5.) for a in ([0,5,6],[0,4,5],[0,7,4],[1,1,1])]
        self.assertEqual(m.common_stop(rx),101)
        rx[0]=m.crossing(self.t,np.array([6,7,4]),5.)
        self.assertIsNone(m.common_stop(rx))


class Archives(unittest.TestCase):
    def test_drift(self):
        data={'sim_yaw':np.arange(4.)}
        record={'metrics':{'foo':1}}
        mutated={'sim_yaw':data['sim_yaw']+1.e-12}
        for scores,curves in [({'foo':2},data),({'foo':1},mutated),({'foo':1},{})]:
            with self.assertRaises(ValueError):
                m.match_archive(scores,curves,record,data)
        self.assertEqual(m.match_archive(record['metrics'],data,record,data),1)


class Pair(unittest.TestCase):
    def test_matching_times(self):
        v=dict(imu_ns=np.array([0,5,10]),state_ns=np.arange(0,11,2),sim_yaw=np.zeros(3),
               sim_tilt=np.zeros(3),sim_q=np.full((6,12),2.),sim_wheel=np.full((6,4),4.),
               sim_gyro_z=np.zeros(3),sim_xyz=np.zeros((3,3)))
        w={k:x.copy() for k,x in v.items()}
        w['sim_q'][1:4]=1.
        w['sim_wheel'][1:4]=2.
        vals=m.distances(v,w,1,6)
        self.assertEqual(vals['imu'],1)
        self.assertEqual(vals['state'],3)
        self.assertEqual(vals['leg_rad'],1.)
        self.assertEqual(vals['wheel_rad_s'],2.)
        w['imu_ns']+=1
        with self.assertRaises(ValueError):
            m.distances(v,w,1,6)


def readback():
    """Explicit file audit. Direct invocation only. Unit discovery needs no new files."""
    import csv
    import hashlib
    import json
    from itertools import pairwise
    import math

    class NativeFiles(unittest.TestCase):
        def records(self):
            for n in m.tc.CASES:
                c,h=m.source(n)
                for step in m.STEPS:
                    path=m.DEST/f'{n}-{step}.npz'
                    r=json.loads(path.with_suffix('.json').read_text())
                    with np.load(path,allow_pickle=False) as f:
                        yield c,h,step,r,dict(f)

        def test_clock_and_archive(self):
            matched=0
            for c,h,step,r,v in self.records():
                t,u=h[3:5]
                events=set()
                for j,key in enumerate(m.dyn.JOINTS):
                    shift=4000000 if key.endswith('_hip_joint') else 0
                    switch=np.where((np.diff(u[:,j,:],axis=0)!=0).any(axis=-1))[0]+1
                    events.update(x for x in (t[switch]+shift).tolist() if h[0]<=x<=h[1])
                times=sorted(set(range(int(h[0]),int(h[1]),step))|events|{int(h[1])})
                self.assertEqual(r['solver_steps'],len(times)-1)
                self.assertEqual(len(events),r['event_count'])
                self.assertEqual(hashlib.sha256(np.array(times,dtype='int64').tobytes()).hexdigest(),
                                 r['grid_sha256'])
                np.testing.assert_array_equal(t,v['t_ns']+r['anchor_ns'])
                np.testing.assert_array_equal(u,v['mit'])
                if step in (500000,250000):
                    tag='ref_j' if step==500000 else 'ref_j_half'
                    with np.load(m.tc.ARCHIVE/'curves'/f"{c['name']}-{tag}.npz") as z:
                        self.assertEqual(len(z.files),33)
                        for key in z:
                            np.testing.assert_array_equal(z[key],v[key])
                            matched+=1
            self.assertEqual(matched,264)

        def test_per_trial_and_censoring(self):
            for c,h,step,r,v in self.records():
                t=v['imu_ns']
                q=v['sim_quat']
                q=q/np.linalg.norm(q,axis=1,keepdims=True)
                angle=np.rad2deg(np.arccos(np.clip(1.-2.*(q[:,0]**2+q[:,1]**2),-1.,1.)))
                np.testing.assert_allclose(angle,v['sim_tilt'],atol=1e-8)
                i=next((j for j,x in enumerate(abs(angle-v['real_tilt'])) if x>5.),None)
                self.assertIsNotNone(i)
                self.assertGreater(i,0)
                self.assertEqual(t[i],r['events']['tilt5']['first_bad_ns'])
                self.assertEqual(t[i-1],r['events']['tilt5']['last_ok_ns'])
                self.assertIn('tilt',r['metrics']['summary']['screen_failures'])
                self.assertFalse(r['independent'] or r['physical_transfer'])
                self.assertEqual(r['status'],'aborted')
                z=t>=t[-1]-500000000
                for kind in ('sim','real'):
                    self.assertAlmostEqual(np.median(v[f'{kind}_yaw'][z]),r['metrics']['summary'][f'{kind}_end_deg'])
                self.assertLessEqual(r['switch_ns'],t[i-1]-10**9)

        def test_adjacent_pairs(self):
            with (m.DEST/'相邻时步差.csv').open(encoding='utf-8-sig') as f:
                rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),36)
            for n in m.tc.CASES:
                a=m.tc.load_case(n)
                traces=[]
                for step in m.STEPS:
                    with np.load(m.DEST/f'{n}-{step}.npz') as f:
                        traces.append(dict(f))
                first=min(np.where(abs(z['sim_tilt']-z['real_tilt'])>5.)[0][0] for z in traces)
                stop=traces[0]['imu_ns'][first-1]
                for j,(v,w) in enumerate(pairwise(traces)):
                    items=[row for row in rows if row['case']==n and int(row['step_ns'])==m.STEPS[j+1]]
                    self.assertEqual({item['phase'] for item in items},{'prefix','first_1s','all'})
                    for item in items:
                        if item['phase']=='prefix':
                            self.assertEqual(int(item['start_ns']),a['switch']-a['anchor'])
                            self.assertEqual(int(item['stop_ns']),stop)
                        for field,col,axis in [('sim_wheel','wheel_rad_s','state_ns'),('sim_yaw','yaw_deg','imu_ns'),
                                               ('sim_tilt','tilt_deg','imu_ns'),('sim_q','leg_rad','state_ns')]:
                            take=(v[axis]>=int(item['start_ns']))&(v[axis]<=int(item['stop_ns']))
                            x=(v[field][take]-w[field][take]).reshape(-1)
                            self.assertAlmostEqual(np.linalg.norm(x)/math.sqrt(len(x)),float(item[col]))

    suite=unittest.defaultTestLoader.loadTestsFromTestCase(NativeFiles)
    raise SystemExit(0 if unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful() else 1)


if __name__=='__main__':
    readback()
