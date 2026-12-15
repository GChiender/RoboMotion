import unittest
from s2r_traction.rgb_gate import Gate, MS


def sample(n=0,ready=0,age=200,alarm=False,early=None,bad=False):
    return dict(batch=n,ready_ns=ready*MS,age_ns=age*MS,conversion_ns=0,
                strict_links=not bad,invalid=[],alarm=alarm,people_risk=alarm,seq=4473+n,
                early=[] if early is None else [(early*MS,True,'video2')])


class Rules(unittest.TestCase):
    def test_new_full_required(self):
        g=Gate([sample()],'strict')
        self.assertEqual([g.tick(t*MS)['admit'] for t in [0,20]], [True,False])

    def test_legacy_reuse_visible(self):
        g=Gate([sample()],'legacy')
        self.assertEqual([g.tick(t*MS)['admit'] for t in [0,20,60]], [True,True,False])

    def test_cover_and_conversion(self):
        for age,delta,expect in [(230,0,True),(230,1,False),(231,0,False),(251,0,False)]:
            g=Gate([dict(sample(age=age),conversion_ns=delta)],'strict')
            self.assertEqual(g.tick(0)['admit'],expect)

    def test_alarm_before_full_cannot_authorize(self):
        for method,trip in [('strict',40),('early',20)]:
            g=Gate([sample(ready=40,alarm=True,early=1)],method,handoff=0)
            rows=[g.tick(i*MS) for i in (0,20,40)]
            self.assertEqual(next(i*20 for i,r in enumerate(rows) if not r['admit']),trip)
            self.assertEqual(rows[0]['alerts'],[])
            self.assertTrue(rows[2]['person'])

    def test_late_alarm_retained_after_failure(self):
        g=Gate([sample(age=255,alarm=True),sample(1,100)],'early')
        r=g.tick(0)
        self.assertTrue(r['person'] and r['invalid'])
        self.assertFalse(g.tick(100*MS)['admit'])

    def test_no_skip(self):
        g=Gate([sample(),sample(2,20)],'strict')
        self.assertTrue(g.tick(0)['admit'])
        self.assertIn('sequence',g.tick(20*MS)['issues'])

    def test_telemetry_gap_without_frame(self):
        for event,expected in [(0,0),(1,20)]:
            g=Gate([sample(ready=80)],'early',faults=[(event,'imu_rx')],handoff=0)
            self.assertEqual(next(i for i in (0,20) if not g.tick(i*MS)['admit']),expected)

    def test_no_full_or_no_range(self):
        self.assertFalse(Gate([sample()],'strict').tick(0,False)['admit'])
        self.assertFalse(Gate([sample(ready=10)],'strict').tick(0)['admit'])
        self.assertFalse(Gate([sample(bad=True)],'strict').tick(0)['admit'])

    def test_no_intertick_erasure(self):
        g=Gate([sample(alarm=True),sample(1,10)],'strict')
        self.assertFalse(g.tick(20*MS)['admit'])

    def test_deadline_before_tick(self):
        g=Gate([sample(ready=260)],'early',handoff=0)
        self.assertEqual([g.tick(t*MS)['admit'] for t in (220,240,260)],[True,False,False])

class Agent(unittest.TestCase):
    def start(self,method):
        from patrol30.dispatch import Dispatch
        from contextlib import closing
        g=Gate([sample(age=218)],method)
        with closing(Dispatch('demo-'+method,':memory:')) as graph:
            out=[]
            for t in [0,20,40]:
                x=g.tick(t*MS)
                y=graph.tick(t,True,visible=x['admit'],healthy=not x['invalid'],clearance_confirmed=x['admit'])
                out.append(y['status'])
            return out

    def test_engine_start(self):
        self.assertEqual(self.start('strict'),['QUEUED','REVIEW','REVIEW'])
        self.assertEqual(self.start('early'),['QUEUED','REVIEW','REVIEW'])

    def test_old_engine_start(self):
        self.assertEqual(self.start('legacy'),['QUEUED','ACCEPTED','REVIEW'])

    def test_silence_between_polls(self):
        from s2r_traction.rgb_gate import telemetry_events
        raw={(0,'imu'):([0,1,2,14],[0,20,42,61],[1]*4,[1,2,3,4])}
        raw[(0,'imu')]=([x*MS for x in raw[0,'imu'][0]],[x*MS for x in raw[0,'imu'][1]],[1]*4,[1,2,3,4])
        events=telemetry_events(raw,{'imu':10*MS},0,61*MS)
        self.assertEqual([(e['at_ns'],e['kind']) for e in events],[(40*MS+1,'imu_rx'),(61*MS,'imu_board')])

class SyntheticControls(unittest.TestCase):
    """Injected 50 Hz laboratory controls to ensure denial is not an always-off stub."""
    def exercise(self,scenario):
        from patrol30.dispatch import Dispatch
        from contextlib import closing
        rows=[sample(n,20*n,age=5,alarm=(scenario=='alarm' and n==3)) for n in range(140)
              if n!=3 or scenario!='drop']
        g=Gate(rows,'early')
        result=[]
        with closing(Dispatch('control-'+scenario,':memory:')) as graph:
            for t in range(0,2800,20):
                d=g.tick(t*MS,proof=scenario!='no_range' or t!=60)
                result.append(graph.tick(t,True,person=d['person'],occupied=d['block'],healthy=not d['invalid'],
                    visible=bool(d['admit'] or d['person'] or d['block']),clearance_confirmed=d['admit']))
        return result

    def test_clear_control(self):
        result=self.exercise('clear')
        self.assertEqual(result[0]['status'],'QUEUED')
        self.assertTrue(all(x['permit'] for x in result[1:]))

    def test_no_automatic_restart(self):
        for case in ('drop','alarm','no_range'):
            result=self.exercise(case)
            self.assertTrue(result[2]['permit'])
            self.assertTrue(all(not x['permit'] and 'STOP' in x['effects'] for x in result[3:]))
