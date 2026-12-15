from unittest import TestCase
from s2r_unseen.agent import schedule

def plan(key):
    return dict(device=False,authorized=False,job=key,patrol_ok=True,trace='a'*64,
          receipts=[dict(station=i,image=str(i)*64,accepted=1) for i in [1,2,3]])
def run(k):
    return dict(plan(k),reproduced=True)
class Dispatch(TestCase):
    def test_accepted(self):
        result=schedule(['单穿/Z431','后向/Z432'],plan,run)
        self.assertEqual(result['state'],'COMPLETED')
        self.assertEqual(len(result['runs']),2)
        self.assertFalse(result['authorized'])
    def test_closed(self):
        calls=[]
        def mismatch(k):
            calls.append(k)
            d=run(k)
            d['receipts'][1]['image']='5'*64
            return d
        result=schedule(['单穿/Z431','后向/Z432'],plan,mismatch)
        self.assertEqual(result['state'],'REVIEW')
        self.assertEqual(calls,['单穿/Z431'])
        self.assertEqual(result['remaining'],['后向/Z432'])
    def test_abort(self):
        def no(k):return dict(plan(k),patrol_ok=False)
        self.assertEqual(schedule(['后向/Z426'],no,lambda k:dict(no(k),reproduced=True))['state'],'REVIEW')
    def test_reject_duplicates_and_external_jobs_before_start(self):
        for v in ['单穿/Z401','空场/Z433','东廊/Z426','真机/Z401','后向/Z428/','后向/../x']:
            with self.assertRaises(ValueError):schedule(['单穿/Z401',v],plan,run)
    def test_unavailable(self):
        def fail(k):raise TimeoutError
        r=schedule(['空场/Z401'],plan,fail)
        self.assertEqual(r['state'],'REVIEW')
        self.assertFalse(r['runs'][0]['passed'])
