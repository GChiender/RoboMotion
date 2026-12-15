import unittest
from s2r_rebound.clock import Slot

def opened():
    s=Slot('J1',0)
    for t in (0,100,200):
        s.frame(t+100,t,0,'open')
    return s

class ClockTest(unittest.TestCase):
    def test_valid_delay(self):
        s=opened()
        s.prepare(400,300,0,False)
        r=s.commit(('J1',0),500,600,600,0,False)
        self.assertEqual('go',r['decision'])

    def test_late_request(self):
        s=opened()
        s.prepare(400,350,0,False)
        r=s.commit(('J1',0),601,600,600,0,False)
        self.assertEqual('hold',r['decision'])

class SlotFailures(unittest.TestCase):
    def trial(self,**change):
        s=opened()
        s.prepare(400,300,0,False)
        opts=dict(key=('J1',0),arrived=500,now=600,stamp=600,rev=0,blocked=False)
        opts.update(change)
        return s.commit(**opts)['decision']

    def test_request_boundary(self):
        for t in [400,599,600]:
            self.assertEqual('go',self.trial(arrived=t))
        for t in [None,399,601,400.,True]:
            self.assertEqual('hold',self.trial(arrived=t))

    def test_exact_deadline(self):
        for t in [599,601,600.]:
            self.assertEqual('hold',self.trial(now=t,stamp=t))

    def test_timestamp(self):
        for t in [None,599,601,600.]:
            self.assertEqual('hold',self.trial(stamp=t))

    def test_forged_key(self):
        self.assertEqual('hold',self.trial(key=('J2',0)))

    def test_version_changed(self):
        self.assertEqual('hold',self.trial(rev=1,blocked=True))

    def test_same_value_new_revision(self):
        self.assertEqual('hold',self.trial(rev=2))

    def test_same_revision_wrong_value(self):
        self.assertEqual('hold',self.trial(blocked=True))

    def test_invalid_value(self):
        for v in [None,0,'false']:
            self.assertEqual('hold',self.trial(blocked=v))

    def test_invalid_revision(self):
        for v in [None,False,-1,0.]:
            self.assertEqual('hold',self.trial(rev=v))

    def test_monitor(self):
        for k in ['online','localized','still']:
            for v in [False,None,1]:
                self.assertEqual('hold',self.trial(**{k:v}))

    def test_cancel_before(self):
        s=opened()
        s.prepare(400,300,0,False)
        s.cancel()
        self.assertEqual('revoked',s.commit(('J1',0),500,600,600,0,False)['reason'])

    def test_repeat_commit(self):
        s=opened()
        s.prepare(400,300,0,False)
        self.assertEqual('go',s.commit(('J1',0),500,600,600,0,False)['decision'])
        self.assertEqual('hold',s.commit(('J1',0),500,600,600,0,False)['decision'])

    def test_retry_after_failure_needs_new_frames(self):
        s=opened()
        s.prepare(400,300,0,False)
        self.assertEqual('hold',s.commit(('J1',0),500,600,599,0,False)['decision'])
        self.assertEqual('hold',s.commit(('J1',0),500,600,600,0,False)['decision'])

    def test_prepare_does_not_release(self):
        s=opened()
        self.assertEqual('hold',s.prepare(400,300,0,False)['decision'])

    def test_old_maps_fail(self):
        for stamp in (0,299,401,None):
            s=opened()
            s.prepare(400,stamp,0,False)
            self.assertEqual('hold',s.commit(('J1',0),500,600,600,0,False)['decision'])

    def test_consistent_closure_replans_only(self):
        s=Slot('J2',1000)
        for t in [1000,1100,1200]:
            s.frame(t+100,t,1,'closed')
        s.prepare(1400,1300,1,True)
        self.assertEqual('replan',s.commit(('J2',1000),1500,1600,1600,1,True)['decision'])

    def test_invalid_rgb_consumes(self):
        for x in ('unknown','closed',None):
            s=Slot('J1',0)
            s.frame(100,0,0,'open')
            s.frame(200,100,0,x)
            s.frame(300,200,0,'open')
            s.prepare(400,300,0,False)
            self.assertEqual('hold',s.commit(('J1',0),500,600,600,0,False)['decision'])

    def test_old_frame(self):
        s=Slot('J2',1000)
        self.assertEqual('order',s.frame(100,0,0,'open')['reason'])

    def test_double_preparation(self):
        s=opened()
        s.prepare(400,300,0,False)
        s.prepare(400,300,0,False)
        self.assertEqual('hold',s.commit(('J1',0),500,600,600,0,False)['decision'])

def event(i):
    return dict(status='ACCEPTED' if i==12 else 'QUEUED' if i==11 else 'HOLD',
        stopped=True,ok=1<=i<=11,block=i==0,job='J2',hash=f'event{i}',ms=600+200*i,cursor=0)


def staged():
    s=opened()
    s.prepare(400,300,0,False)
    s.commit(('J1',0),500,600,600,0,False)
    return s


class Handoff(unittest.TestCase):
    def test_final_change(self):
        s=staged()
        for i in range(12):
            t=600+i*200
            self.assertFalse(s.follow(t,t,0,False,event(i)))
        self.assertFalse(s.follow(3000,3000,1,True,event(12)))

    def run_events(self,at=-1,fault=None):
        s=staged()
        effects=[]
        for i in range(13):
            t=600+i*200
            e=event(i)
            opts=dict(now=t,stamp=t,rev=0,blocked=False,event=e)
            if i==at:
                fault(s,opts)
            if s.follow(**opts):
                effects.append(i)
        return effects

    def test_recorded_event_hash_changes(self):
        self.assertEqual([12],self.run_events())

    def test_revoke_all_slots(self):
        for i in range(13):
            self.assertFalse(self.run_events(i,lambda s,o:s.cancel()))

    def test_any_dropout_fails(self):
        for key,val in [('rev',2),('stamp',-1),('online',False),('localized',None)]:
            for i in range(13):
                self.assertFalse(self.run_events(i,lambda s,o:o.update({key:val})))

    def test_different_plan(self):
        for key,val in [('job','X'),('cursor',1),('ms',601),('block',True),('ok',False)]:
            self.assertFalse(self.run_events(1,lambda s,o:o['event'].update({key:val})))

    def test_cannot_skip_clearance(self):
        self.assertFalse(staged().follow(600,600,0,False,dict(event(12),ms=600)))

    def test_original_unchanged_grant(self):
        s=staged()
        e=dict(event(12),job='J1',ms=600)
        self.assertTrue(s.follow(600,600,0,False,e))
        self.assertFalse(s.follow(600,600,0,False,e))

class RequestIdentity(unittest.TestCase):
    def test_unbound_attempt_value_is_not_an_id(self):
        s=opened()
        s.prepare(400,300,0,False)
        self.assertEqual('hold',s.commit('J1',500,600,600,0,False)['decision'])

    def test_same_job_previous_attempt_cannot_reply(self):
        s=Slot('J1',1000)
        for t in [1000,1100,1200]:
            s.frame(t+100,t,0,'open')
        s.prepare(1400,1300,0,False)
        self.assertEqual('hold',s.commit(('J1',0),1500,1600,1600,0,False)['decision'])
