from unittest import TestCase
from s2r_still.dispatch import schedule

class Queue(TestCase):
    def setUp(self):
        self.jobs=['驻停后向/W101','改线空场/W102']
        self.calls=[]
    def inspect(self,g,s):
        return dict(group=g,site=s,device=False,authorized=False,trace='a'*64,patrol_ok=True,expected_votes=[dict(station=str(k),accepted='1') for k in (1,2,3)])
    def act(self,g,s):
        self.calls.append((g,s))
        given=self.inspect(g,s)
        del given['expected_votes']
        return dict(given,reproduced=True,receipts=[dict(station=k,accepted=1) for k in (1,2,3)])
    def test_all_input_checked_before_running(self):
        for last in ['真机/W101','改线空场/W102','驻停后向/../W101','改线空场/W133','改线空场/W102;','驻停后向/W100']:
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
        self.assertEqual(self.calls,[('驻停后向','W101'),('改线空场','W102')])
        self.assertFalse(r['authorized'])
    def test_worker_failure(self):
        def fail(*args):raise RuntimeError('avoid echoing worker output')
        r=schedule(self.jobs,self.inspect,fail)
        self.assertEqual(r['state'],'REVIEW')
        self.assertNotIn('echoing',str(r))
    def test_reject_cross_trial_station(self):
        import json
        from pathlib import Path
        from s2r_still.dispatch import preflight
        record=json.loads(Path(__file__).with_name('完成.json').read_text())['runs'][0]
        def wrong(g,s):
            result=json.loads(json.dumps(record['evidence']))
            result['receipts'][1]['image']='b'*64
            return result
        self.assertEqual(schedule([record['job']],preflight,wrong)['state'],'REVIEW')
