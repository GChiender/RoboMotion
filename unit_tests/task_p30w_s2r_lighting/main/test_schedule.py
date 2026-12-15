from unittest import TestCase
from s2r_lighting.dispatch import schedule

class Queue(TestCase):
    def setUp(self):
        self.jobs=['改线后向/W101','原路空场/W102']
        self.calls=[]
    def inspect(self,g,s):
        return dict(group=g,site=s,device=False,authorized=False,trace='a'*64,patrol_ok=True)
    def act(self,g,s):
        self.calls.append((g,s))
        return dict(self.inspect(g,s),reproduced=True,receipts=[dict(station=k,accepted=1) for k in (1,2,3)])
    def test_all_input_checked_before_running(self):
        for last in ['真机/W101','原路空场/W102','改线后向/../W101','原路空场/W133','原路空场/W102;','改线后向/W100']:
            with self.assertRaises(ValueError):schedule(self.jobs+[last],self.inspect,self.act)
        self.assertEqual([],self.calls)
    def test_bad_receipt_blocks_next(self):
        for data in [dict(trace='b'*64),dict(authorized=True),dict(reproduced=False),dict(receipts=[]),dict(patrol_ok=False),dict(site='W104')]:
            self.calls.clear()
            r=schedule(self.jobs,self.inspect,lambda g,s:dict(self.act(g,s),**data))
            self.assertEqual((len(self.calls),r['state'],r['remaining']),(1,'REVIEW',self.jobs[1:]))
    def test_pass_order(self):
        r=schedule(self.jobs,self.inspect,self.act)
        self.assertEqual(r['state'],'COMPLETED')
        self.assertEqual(self.calls,[('改线后向','W101'),('原路空场','W102')])
        self.assertFalse(r['authorized'])
    def test_worker_failure(self):
        def fail(*args):raise RuntimeError('avoid echoing worker output')
        r=schedule(self.jobs,self.inspect,fail)
        self.assertEqual(r['state'],'REVIEW')
        self.assertNotIn('echoing',str(r))
