from unittest import TestCase
from s2r_impact.stream_core import dispatch

class Dispatch(TestCase):
    def test_early(self):
        self.assertEqual(dispatch({1:100},True),[1])
        self.assertEqual(dispatch({1:100},False),[])
        self.assertEqual(dispatch({1:100,0:124},True),[1,0])
        self.assertEqual(dispatch({1:100,0:124},False),[0,1])

from s2r_impact.stream_core import slack
MS=1_000_000
class Service(TestCase):
    def test_boundary(self):
        self.assertEqual(slack(0,1,100*MS,202*MS,250*MS)['gap'],1)
        self.assertEqual(slack(0,1,100*MS,202*MS,250*MS-1)['gap'],0)

from s2r_impact.stream_core import positive
class Veto(TestCase):
    def sample(self):
        return dict(done_ns=200,v0_due_ns=100,v0_first_ns=150,v0_alarm=0,v0_people=0,
                    v2_due_ns=80,v2_first_ns=90,v2_alarm=1,v2_people=1)
    def test_no_wait(self):
        self.assertEqual(positive(self.sample()),[[90,True,'video2']])
    def test_alarm_only(self):
        self.assertFalse(positive(dict(self.sample(),v2_alarm=0,v2_people=0)))
        self.assertEqual(positive(dict(self.sample(),v0_alarm=1)),[[90,True,'video2'],[150,False,'video0']])
    def test_wrong_clock(self):
        for row in (dict(self.sample(),v2_first_ns=79),dict(self.sample(),done_ns=149)):
            with self.assertRaises(ValueError):positive(row)
    def test_pending_blocks_otherwise_valid(self):
        from s2r_async.schedule import Calendar
        c=Calendar()
        for i in range(4):c.add((i,i*20*MS,i*20*MS+5*MS,0,(0,0),True))
        c.add((4,80*MS,130*MS,0,(0,1),True),[(90*MS,True)])
        self.assertEqual([c.sample(i*20*MS)['valid'] for i in range(1,8)],[False,False,True,True,False,False,False])
    def test_stale_latches(self):
        from s2r_async.schedule import Calendar
        c=Calendar()
        c.add((0,0,0,0,(0,0),True))
        out=[c.sample(i*20*MS) for i in range(13)]
        self.assertIsNone(out[-2]['fault'])
        self.assertEqual(out[-1]['fault'],'image_deadline')
    def test_gap_fails_closed(self):
        from s2r_async.schedule import Calendar
        c=Calendar()
        c.add((0,0,0,0,(0,0),True))
        c.add((2,20*MS,20*MS,0,(0,0),True))
        c.sample(0)
        self.assertEqual(c.sample(20*MS)['fault'],'sequence')

class Audit(TestCase):
    def test_invalid_dispatch(self):
        for r in [{2:100},{1:-1},{1:1.2}]:
            with self.assertRaises(ValueError):dispatch(r,True)
        self.assertEqual(dispatch({1:10,0:10},True),[0,1])
    def test_interval(self):
        s=slack(0,0,100*MS,202*MS,230*MS)
        self.assertEqual(s['all_phases'],1)
        self.assertEqual(slack(0,0,100*MS,202*MS,230*MS+1)['all_phases'],0)
        self.assertEqual(s['interval_ns']+s['until_queue_ns']+s['remaining_path_ns']+s['slack_ns'],250*MS)
    def test_clock_reversal(self):
        for x in [(1,0,1,5,6),(0,-1,1,5,6),(0,0,1,5,4)]:
            with self.assertRaises(ValueError):slack(*x)

from s2r_impact.stream_core import eligible
class Preview(TestCase):
    def test_expiry(self):
        self.assertTrue(eligible(8*MS,False))
        self.assertFalse(eligible(8*MS+1,False))
        self.assertFalse(eligible(1,True))
        self.assertFalse(eligible(-1,False))
