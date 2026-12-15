from unittest import TestCase
from unittest.mock import Mock
from s2r_foresight import agent

class Dispatch(TestCase):
    jobs=['空场/J533','后向/J501']
    def record(self,k):
        return dict(job=k,route='EAST',device=False,authorized=False,patrol_ok=True,
            receipts=[dict(station=str(i),accepted='1',image='a'*64) for i in range(1,4)])
    def simulate(self,k,mode):
        state='EVIDENCE_MATCH' if mode=='ok' else 'REVIEW'
        return dict(record=self.record(k),reproduced=True,contact=mode,review=dict(state=state,signed=3))
    def test_reject_injection(self):
        for js in [[],['空场/J533','空场/J533'],['硬件/J501'],['空场/J501','../空场/J501']]:
            fn=Mock()
            with self.assertRaises(ValueError):agent.schedule(js,inspect=fn)
            fn.assert_not_called()
    def test_never_launch_review(self):
        fn=Mock()
        q=agent.schedule(['空场/J536',*self.jobs],launch=fn)
        self.assertEqual(q['state'],'REVIEW')
        self.assertEqual(q['remaining'],self.jobs)
        self.assertEqual(q['runs'][0]['route'],'REVIEW')
        fn.assert_not_called()
    def test_fresh(self):
        for mode in ['ok','unavailable','trip']:
            fn=Mock(side_effect=self.simulate)
            r=agent.schedule(self.jobs,mode,self.record,fn)
            self.assertEqual(r['state'],'COMPLETED' if mode=='ok' else 'REVIEW')
            self.assertEqual(fn.call_count,2 if mode=='ok' else 1)
            self.assertFalse(r['authorized'])
    def test_default_missing(self):
        d=agent.schedule(self.jobs,inspect=self.record,launch=self.simulate)
        self.assertEqual(d['remaining'],self.jobs[1:])
        self.assertEqual(d['state'],'REVIEW')
    def test_mismatch(self):
        for case in ('route','replay','fault','order','hardware','expired'):
            def fake(k,mode):
                r=self.simulate(k,mode)
                if case=='route':r['record']['route']='ORIGINAL'
                if case=='replay':r['record']['receipts'][1]['image']='1'*64
                if case=='fault':raise TimeoutError
                if case=='order':r['record']['receipts'].reverse()
                if case=='hardware':r['record']['device']=True
                if case=='expired':r['contact']='trip'
                return r
            q=agent.schedule(self.jobs,'ok',self.record,fake)
            self.assertEqual(q['remaining'],self.jobs[1:])
            self.assertEqual(q['state'],'REVIEW')
