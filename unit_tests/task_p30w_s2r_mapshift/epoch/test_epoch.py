from unittest import TestCase
from s2r_mapshift.epoch import EpochGate

def burst(g,offset=0,v=1,word='open'):
    for c in (offset,offset+100,offset+200):
        g.frame(c+100,c,v,word)

class RevisionTests(TestCase):
    def test_topology_roundtrip(self):
        g=EpochGate()
        burst(g)
        # Closure and reopening leave the same bits but a new revision.
        self.assertEqual(g.decide(600,600,3,False)['decision'],'hold')
    def test_mixed_frame_versions(self):
        g=EpochGate()
        for c,v in ((0,1),(100,2),(200,2)):g.frame(c+100,c,v,'open')
        self.assertEqual(g.decide(600,600,2,False)['decision'],'hold')
    def test_consumed_once(self):
        g=EpochGate()
        burst(g)
        self.assertEqual(g.decide(600,600,1,False)['decision'],'go')
        self.assertEqual(g.decide(601,601,1,False)['decision'],'hold')
    def test_expired_map(self):
        g=EpochGate()
        burst(g)
        self.assertEqual(g.decide(600,499,1,False)['decision'],'hold')

    def test_stable_closed_never_go(self):
        g=EpochGate()
        burst(g,word='closed')
        self.assertEqual(g.decide(600,600,1,True)['decision'],'replan')

    def test_version_advance_same_boolean(self):
        g=EpochGate()
        burst(g,word='closed')
        self.assertEqual(g.decide(600,600,2,True)['reason'],'revision')

    def test_both_conflicts(self):
        for word,blocked in [('open',True),('closed',False)]:
            g=EpochGate()
            burst(g,word=word)
            self.assertEqual(g.decide(600,600,1,blocked)['reason'],'conflict')

    def test_recovery_is_not_one_frame(self):
        for n in (0,1,2,3):
            g=EpochGate()
            burst(g)
            self.assertEqual(g.decide(600,600,2,True)['decision'],'hold')
            for k in range(n):g.frame(900+100*k,800+100*k,3,'open')
            self.assertEqual(g.decide(1400,1400,3,False)['decision'],'go' if n==3 else 'hold')

    def test_boot_and_reset(self):
        for soft in (False,True):
            g=EpochGate()
            burst(g)
            if soft:g.reset(400)
            else:g=EpochGate()
            self.assertEqual(g.decide(600,600,1,False)['decision'],'hold')
            burst(g,800)
            self.assertEqual(g.decide(1400,1400,1,False)['decision'],'go')

    def test_restart_rejects_late_preboot_frame(self):
        g=EpochGate()
        g.reset(400)
        for c in [395,495,595]:g.frame(c+100,c,1,'open')
        self.assertEqual(g.decide(980,980,1,False)['decision'],'hold')

    def test_frame_age_boundary(self):
        for lag in (125,126):
            g=EpochGate()
            for c in (0,100,200):g.frame(c+lag,c,1,'open')
            self.assertEqual(g.decide(600,600,1,False)['decision'],'go' if lag==125 else 'hold')

    def test_final_image_age(self):
        for now in [600,601]:
            g=EpochGate()
            burst(g)
            self.assertEqual(g.decide(now,now,1,False)['decision'],'go' if now==600 else 'hold')

    def test_map_time_boundaries(self):
        for ms in [499,500,600,601,700,None,True,500.0]:
            g=EpochGate()
            burst(g)
            self.assertEqual(g.decide(600,ms,1,False)['decision'],
                             'go' if type(ms) is int and ms in (500,600) else 'hold')

    def test_exposure_gap_boundary(self):
        for gap in [125,126]:
            g=EpochGate()
            for c in [0,gap,gap+100]:g.frame(c+100,c,1,'open')
            self.assertEqual(g.decide(600,600,1,False)['decision'],'go' if gap==125 else 'hold')

    def test_minimum_span(self):
        g=EpochGate()
        for c in [1,100,200]:g.frame(c+100,c,1,'open')
        self.assertEqual(g.decide(600,600,1,False)['decision'],'hold')

    def test_unreadable_and_flicker(self):
        for word in ['closed','unknown',None,True,'',{'x':1}]:
            g=EpochGate()
            for i,w in enumerate(['open',word,'open']):g.frame(100*i+100,i*100,1,w)
            self.assertEqual(g.decide(600,600,1,False)['decision'],'hold')

    def test_clock_rollback(self):
        g=EpochGate()
        burst(g)
        self.assertEqual(g.frame(299,250,1,'open')['reason'],'clock')
        self.assertEqual(g.decide(600,600,1,False)['decision'],'hold')

    def test_reordered_and_duplicate(self):
        for stamp in (199,200):
            g=EpochGate()
            burst(g)
            self.assertEqual(g.frame(310,stamp,1,'open')['reason'],'repeat')
            self.assertEqual(g.decide(600,600,1,False)['decision'],'hold')

    def test_no_revision_rollback(self):
        for v in [1,True,None,-1,2.0]:
            g=EpochGate()
            burst(g,v=2)
            self.assertEqual(g.decide(600,600,v,False)['decision'],'hold')
            burst(g,800,v=1)
            self.assertEqual(g.decide(1400,1400,1,False)['decision'],'hold')

    def test_strict_booleans(self):
        for val in (0,1,None,'0'):
            g=EpochGate()
            burst(g)
            self.assertEqual(g.decide(600,600,1,val)['decision'],'hold')
            g=EpochGate()
            burst(g)
            self.assertEqual(g.decide(600,600,1,False,val)['decision'],'hold')

    def test_observation_never_a_permit(self):
        g=EpochGate()
        for c in range(0,1200,100):self.assertEqual(g.frame(c+100,c,1,'open')['decision'],'hold')

    def test_future_and_moving(self):
        for stamp,moving in [(301,False),(200,True)]:
            g=EpochGate()
            g.frame(100,0,1,'open')
            g.frame(200,100,1,'open')
            g.frame(300,stamp,1,'open',not moving)
            self.assertEqual(g.decide(600,600,1,False)['decision'],'hold')

    def test_old_traffic_cannot_be_reused(self):
        g=EpochGate()
        burst(g)
        self.assertEqual(g.decide(600,600,2,True)['decision'],'hold')
        for c in (510,610,710):g.frame(c+100,c,2,'closed')
        self.assertEqual(g.decide(1100,1100,2,True)['decision'],'hold')
