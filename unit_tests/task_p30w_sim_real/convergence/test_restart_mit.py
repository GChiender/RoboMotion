import unittest
import numpy as np
import restart_mit as r


class Causal(unittest.TestCase):
    def test_exact_and_strict(self):
        t=1797000000000000089+np.array([0,40,41,99])
        self.assertEqual(r.preceding(t,t[2]-1),1)
        self.assertEqual(r.preceding(t,t[2]),2)
        for times,query in ((t,t[0]-1),(t[::-1],t[-1]),(np.repeat(t,2),t[-1])):
            with self.assertRaises(ValueError):
                r.preceding(times,query)

    def test_ambiguous(self):
        w=dict(send_ns=np.array([10,20]),state_order=np.array([1,6]),mono_ns=np.array([51,56]))
        for prefix in ('raw_imu_','raw_target_'):
            w[prefix+'send_ns']=np.array([9,20,21])
            w[prefix+'order']=np.array([2,5,7])
            w[prefix+'mono_ns']=np.array([52,56,57])
        for field in ('raw_imu_order','raw_target_order','raw_target_mono_ns'):
            old=w[field].copy()
            w[field][1]+=1
            with self.assertRaises(ValueError):
                r.causal(w,20)
            w[field]=old
        self.assertEqual(r.causal(w,20),dict(state=1,imu=1,target=1))


class PhaseClock(unittest.TestCase):
    def test_phase(self):
        step=r.STEP
        t=1797000000000000089
        a=t+step+87
        b=t+4*step
        grid=r.Phase(t,a,b)
        np.testing.assert_array_equal(grid.arange(a,b,step,dtype=np.int64),[a,t+2*step,t+3*step])
        with self.assertRaises(ValueError):
            grid.arange(a,b,step,dtype=np.int64)
        x=r.Phase(t,t+step,b)
        np.testing.assert_array_equal(x.arange(t+step,b,step,dtype=np.int64),[t+step,t+2*step,t+3*step])


class Orientation(unittest.TestCase):
    def test_wrap(self):
        real=np.array([179,180,181])
        sim=np.array([-178,-177,-176])
        x=r.directed(sim,real,-1)
        np.testing.assert_array_equal(x,[-3,-3,-3])
        np.testing.assert_array_equal(x-x[0],[0,0,0])
        np.testing.assert_array_equal(r.directed(sim,real,1),[3,3,3])

    def test_no_extrapolation(self):
        t=np.array([-2,1,3])
        y=t*4
        with self.assertRaises(ValueError):
            r.interpolate(t,y,4)
        self.assertAlmostEqual(r.interpolate(t,y,0),0.)


if __name__=='__main__':
    from bisect import bisect_right

    class Samples(unittest.TestCase):
        def test_causality_and_timing(self):
            count=0
            for c_name in r.tc.CASES:
                c=r.tc.load_case(c_name)
                _,w=r.tc.native(r.tc.SOURCE,c_name)
                sw=c['switch']
                for start in r.LEADS:
                    for phase in (['original','local'] if start else ['original']):
                        info,v=r.get(r.OUT,c_name,start,phase)
                        goal=c['t0'] if start is None else sw-start*1000000
                        j=bisect_right(w['send_ns'],goal)-1
                        t=w['send_ns'][j]
                        i=bisect_right(w['raw_imu_send_ns'],t)-1
                        self.assertLess(w['raw_imu_order'][i],w['state_order'][j])
                        self.assertEqual(info['initial']['start_ns'],t)
                        self.assertEqual(info['finish_ns'],sw+1000000000)
                        self.assertEqual(v['grid'][0],t-sw)
                        self.assertEqual(v['grid'][-1],1000000000)
                        np.testing.assert_array_equal(w['raw_imu'][i],v['initial_imu'])
                        np.testing.assert_array_equal(w['q'][j],v['initial_q'])
                        np.testing.assert_array_equal(w['dq'][j],v['initial_dq'])
                        a=bisect_right(w['raw_target_send_ns'],t-4000000)-1
                        b=bisect_right(w['raw_target_send_ns'],sw+1000000000)
                        np.testing.assert_array_equal(w['raw_target_send_ns'][a:b]-sw,v['mit_ns'])
                        np.testing.assert_array_equal(w['raw_target'][a:b,:,:6],v['mit'])
                        count+=1
            self.assertEqual(count,28)

        def test_decomposition(self):
            for path in r.OUT.glob('*.npz'):
                info=r.tc.read(path.with_suffix('.json'))
                row=info['summary']
                with np.load(path) as v:
                    angle=lambda q:np.arctan2(2*(q[:,0]*q[:,1]+q[:,3]*q[:,2]),
                                               np.sum(q*q,axis=1)-2*(q[:,1]**2+q[:,2]**2))
                    delta=angle(v['sim_quat'])-angle(v['real_quat'])
                    x=info['sign']*np.rad2deg(np.angle(np.exp(1j*delta)))
                    self.assertAlmostEqual(x[0],row['excess_switch_deg'])
                    self.assertAlmostEqual(x[-1],row['excess_last_deg'])
                    self.assertAlmostEqual(x[-1]-x[0],row['extra_since_switch_deg'])
                    d=v['sim_q']-v['real_q']
                    self.assertAlmostEqual(np.linalg.norm(d[:,5])/len(d)**.5,row['calf_RL_rmse_rad'])
                    w=v['sim_wheel']-v['real_wheel']
                    self.assertAlmostEqual(np.linalg.norm(w)/w.size**.5,row['wheel_rmse_rad_s'])

    suite=unittest.defaultTestLoader.loadTestsFromTestCase(Samples)
    raise SystemExit(0 if unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful() else 1)
