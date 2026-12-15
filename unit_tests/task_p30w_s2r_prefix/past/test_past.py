from unittest import TestCase
import numpy as np
from s2r_prefix.past import reconstruct
from s2r_coasting import brake_sim as base


class Prefix(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.key,cls.raw,cls.args,_=next(base.read(base.DEV))

    def test_last_real_not_fixed_pose(self):
        self.assertEqual(self.key,'CL2')
        p=reconstruct(self.raw,self.args)
        self.assertAlmostEqual(p['mit'][0,0],-.0935863361,places=8)
        self.assertEqual(p['mit_ns'],1797052023887691431-506687)
        self.assertEqual(p['fire_ns'],1797052023887691431-18500770)
        self.assertEqual(p['history'].shape,(5,45))
        self.assertFalse(p['walking'])
        self.assertEqual(p['mit'].shape,(16,6))
        self.assertEqual(p['action'].shape,(12,))
        self.assertAlmostEqual(p['action'][0],(-.0935863361+.05)/.25,places=8)

    def test_no_suffix(self):
        p=reconstruct(self.raw,self.args)
        raw=dict(self.raw)
        for signals,clock in [(('q','dq'),'send_ns'),(('raw_imu',),'raw_imu_send_ns'),
                                (('cmd',),'cmd_t'),(('raw_target',),'raw_target_send_ns')]:
            n=raw[clock].searchsorted(self.args['t'][0])
            for k in (*signals,clock):
                raw[k]=raw[k][:n].copy()
        p2=reconstruct(raw,dict(self.args,t=self.args['t'][:1]))
        for k in p:np.testing.assert_array_equal(p[k],p2[k],err_msg=k)

    def test_stale_clock(self):
        a=self.args['t'][0]
        for name,timestamps in [('raw_target_send_ns',5),('raw_imu_send_ns',20),('send_ns',10),('cmd_t',80)]:
            with self.subTest(name):
                t=self.raw[name].copy()
                end=t.searchsorted(a)
                t[end-1]=t[end-2]-timestamps*base.MS
                with self.assertRaises(ValueError):reconstruct(dict(self.raw,**{name:t}),self.args)

    def test_wrong_mode_or_heartbeat(self):
        for col in (4,6):
            u=self.raw['raw_target'].copy()
            u[self.raw['raw_target_send_ns'].searchsorted(self.args['t'][0])-1,3,col]=3
            with self.assertRaises(ValueError):reconstruct(dict(self.raw,raw_target=u),self.args)
        with self.assertRaises(ValueError):reconstruct(self.raw,dict(self.args,names=self.args['names'][::-1]))

    def test_first_policy_repeat(self):
        from s2r_prefix.past import prime, HERE
        from unittest.mock import patch
        p=reconstruct(self.raw,self.args)
        with patch.object(base.phase,'WORK',HERE):
            runner=base.phase.independent(self.args['cmd'],self.args['t'],base.old.LAG,self.args['params'])
        prime(runner,p)
        np.testing.assert_array_equal(runner.actor.driver.stand._history,p['history'])
        np.testing.assert_array_equal(runner.actor.driver.stand._previous,p['action'])
        np.testing.assert_array_equal(runner.world.previous,p['mit'])
        np.testing.assert_array_equal(runner.actor.feed.stand.anchor,p['anchor'])
        self.assertFalse(runner.actor.driver.mode)
        self.assertFalse(np.shares_memory(runner.world.previous,p['mit']))
        runner.step(None)
        with self.assertRaises(ValueError):prime(runner,p)

    def test_d1_nonzero_hold(self):
        _,raw,args,_=next(base.read(base.CHECK))
        p=reconstruct(raw,args)
        self.assertAlmostEqual(p['anchor'][1],3.56407166,places=7)
        self.assertAlmostEqual(p['mit'][13,2],-.10185242,places=7)
        self.assertAlmostEqual(p['targets'][-1,13,2],-.09918213,places=7)
        self.assertTrue(np.max(abs(p['shaped'][-1]))>.10)


class Hold(TestCase):
    def test_between_policy_fires(self):
        from s2r_prefix.past_audit import wheel
        previous=np.array([.1,0.,0.,0.])
        anchor=np.array([0.,1.,2.,3.])
        packet=np.array([.2,0.,0.,-.1])
        real=anchor-packet
        y=wheel(previous,anchor,real,packet)
        self.assertTrue(y['changed'])
        self.assertAlmostEqual(y['held_peak'],.1)
        self.assertAlmostEqual(y['current_peak'],0)

    def test_d1_cadence_and_priming(self):
        from s2r_prefix.past import prime, HERE
        from s2r_prefix.past_audit import ledger, check_first
        from unittest.mock import patch
        key,raw,args,_=next(base.read(base.CHECK))
        p=reconstruct(raw,args)
        rows=ledger(key,raw,args,p)
        between=[r for r in rows if r['policy']==0 and r['changed']]
        self.assertEqual(len(between),28)
        self.assertTrue(all(r['joint_ns']<r['target_ns'] and r['current_peak']==0 for r in rows))
        ref=check_first(key,raw,args,p)
        with patch.object(base.phase,'WORK',HERE):
            runner=base.phase.independent(args['cmd'],args['t'],base.old.LAG,args['params'])
        prime(runner,p)
        # Recreate first actor call in isolation from the post-start physical integration.
        frame=raw['send_ns'].searchsorted(ref['joint_ns'])
        ii=raw['raw_imu_send_ns'].searchsorted(ref['imu_ns'])
        i=raw['raw_imu'][ii]
        a,b,c,d=i[6:10]/np.linalg.norm(i[6:10])
        down=np.array([-2*(a*c-b*d),-2*(b*c+a*d),2*(a*a+b*b)-1])
        order=[list(raw['joint_names']).index(n) for n in p['names']]
        t=raw['raw_target_send_ns'].searchsorted(ref['target_ns'])
        actual=raw['raw_target'][t,order,:6]
        y=runner.actor.step(i[3:6],down,raw['q'][frame,order],raw['dq'][frame,order],None)
        self.assertAlmostEqual(np.max(abs(actual[:12,0]-y[:12,0])),ref['shaped_first_peak'],places=10)
        np.testing.assert_array_equal(y[12:,2],actual[12:,2])
        self.assertLess(ref['shaped_first_peak'],.012)
        self.assertGreater(ref['zero_first_peak'],.09)

    def test_reject_bad_length(self):
        from s2r_prefix.past_audit import wheel
        with self.assertRaises(ValueError):
            wheel(np.zeros(4),np.zeros(3),np.zeros(4),np.zeros(4))
