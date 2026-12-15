import unittest

class Hold(unittest.TestCase):
    @staticmethod
    def ready(continuous=True):
        from s2r_traction.hold import Monitor
        m=Monitor(continuous)
        for t in range(-600,20,20):
            m.observe(t,(0.,0.),0.,t,t-5)
        return m

    def test_revoke_at_one_update(self):
        m=self.ready()
        self.assertTrue(m.stop)
        m.observe(20,(.0002001,0.),0.,20,15)
        self.assertFalse(m.stop)
        for t in range(40,520,20):m.observe(t,(.0002001,0.),0.,t,t-5)
        self.assertFalse(m.stop)
        m.observe(520,(.0002001,0.),0.,520,515)
        self.assertTrue(m.stop)

    def test_gyro_boundary(self):
        m=self.ready()
        m.observe(20,(0.,0.),.05,20,15)
        self.assertTrue(m.stop)
        m.observe(40,(0.,0.),.05001,40,35)
        self.assertFalse(m.stop)

    def test_stale_missing_future_order_latch(self):
        for args in [(20,0,15),(20,21,15),(40,40,35),(20,20,0),(20,20,21)]:
            m=self.ready()
            t,s,g=args
            m.observe(t,(0.,0.),0.,s,g)
            self.assertFalse(m.stop)
            self.assertTrue(m.fault)
            for n in range(t+20,t+3000,20):m.observe(n,(0.,0.),0.,n,n-5)
            self.assertFalse(m.stop)
            self.assertTrue(m.fault)

    def test_clear_restarts(self):
        m=self.ready()
        m.cross(0,True,False)
        for t in range(20,1200,20):
            m.observe(t,(0.,0.),0.,t,t-5)
            m.cross(t,False,True)
        self.assertFalse(m.releasable(1180))
        m.observe(1200,(0.,0.),.051,1200,1195)
        m.cross(1200,False,True)
        self.assertIsNone(m.since)
        for t in range(1220,3700,20):
            m.observe(t,(0.,0.),0.,t,t-5)
            m.cross(t,False,True)
        self.assertFalse(m.releasable(3680))
        m.observe(3700,(0.,0.),0.,3700,3695)
        m.cross(3700,False,True)
        self.assertTrue(m.releasable(3700))

    def test_watchdog(self):
        m=self.ready()
        m.watch(19)
        self.assertFalse(m.fault)
        m.watch(20)
        self.assertTrue(m.fault)
        self.assertFalse(m.stop)

class AgentProtocol(unittest.TestCase):
    def test_adapter_wrong_id_review(self):
        from s2r_traction.hold import Adapter
        from s2r_contact.grade import gc
        a=gc.Dispatch('P39-hold',':memory:')
        self.addCleanup(a.close)
        hook=Adapter(a)
        self.assertEqual(a.tick(0,True)['status'],'QUEUED')
        start=a.tick(200,True)
        self.assertTrue(start['permit'])
        hook.bad='wrong_id'
        bad=a.tick(400,True,done=True,error_m=.01,error_deg=.1)
        self.assertEqual(bad['status'],'REVIEW')
        hook.after(400,bad)
        self.assertFalse(a.tick(600,True)['permit'])

    def test_pause_resume_real_graph(self):
        from s2r_traction.hold import Adapter
        from s2r_contact.grade import gc
        a=gc.Dispatch('P39-handoff',':memory:')
        self.addCleanup(a.close)
        hook=Adapter(a)
        self.assertEqual(a.tick(0,True)['status'],'QUEUED')
        m=Hold.ready()
        self.assertTrue(a.tick(200,True)['permit'])
        done=a.tick(400,True,done=True,error_m=.01,error_deg=.1)
        self.assertEqual(done['status'],'STEP_DONE')
        hook.after(400,done)
        m.stop=False
        hook.before(600,m)
        self.assertEqual(a.tick(600,False)['status'],'PAUSED')
        m.stop=True
        m.good_since=700
        hook.before(800,m)
        self.assertFalse(a.tick(800,True)['permit'])
        hook.before(1000,m)
        self.assertEqual(a.tick(1000,True)['status'],'ACCEPTED')

    def test_no_automatic_reconcile(self):
        from s2r_traction.hold import Adapter
        from s2r_contact.grade import gc
        a=gc.Dispatch('P39-timeout',':memory:')
        self.addCleanup(a.close)
        hook=Adapter(a)
        m=Hold.ready()
        hook.pending=200
        hook.before(3200,m)
        self.assertEqual(m.fault,'handoff_timeout')
        r=a.tick(3200,False,healthy=False)
        self.assertEqual(r['status'],'REVIEW')
        hook.after(3200,r)
        hook.before(3400,m)
        self.assertIsNone(hook.operator)
        self.assertEqual(a.tick(3400,True)['status'],'REVIEW')
