from unittest import TestCase
from s2r_wheelhold.dispatch import queue,window
def good(s):
    return dict(site=s,device=False,qualified=1,panels=3,unknown=0,completed=1,approved=3,restarts=1)
class QueueTests(TestCase):
    def test_closed_set(self):
        for sites in ([],['K601','K601'],['K000'],['../K601'],['robot']):
            with self.assertRaises(ValueError):queue(sites,good)
    def test_normal(self):
        r=queue(['K601','K614'],good)
        self.assertEqual((r['state'],r['pending'],r['device'],r['authorized']),('COMPLETED',[],False,False))
    def test_veto(self):
        for k,v in [('qualified',0),('site','K602'),('device',True),('panels',1),('approved',2),
                    ('unknown',1),('restarts',2),('completed',0),('qualified',True)]:
            seen=[]
            def trial(s):
                seen.append(s)
                return {**good(s),k:v}
            r=queue(['K601','K602'],trial)
            self.assertEqual((r['state'],seen,r['pending']),('REVIEW',['K601'],['K602']))
    def test_missing(self):
        def missing(s):raise OSError()
        self.assertEqual(queue(['K601','K614'],missing)['state'],'REVIEW')
    def test_clock(self):
        rec=dict(captured=3000,decision=4000,slot=2,action='x',samples=[
         dict(same=True,source='K601/2/contact',sequence=i,at=t,rx=t+20,running=True,tripped=False)
         for i,t in enumerate((4100,4300),1)])
        self.assertEqual(window('K601',rec),dict(first_ms=4320,last_ms=4500,early_ms=320))
        for k,v in [('tripped',True),('same',False),('rx',4501),('source','K602/2/contact')]:
            bad={**rec,'samples':[rec['samples'][0],{**rec['samples'][1],k:v}]}
            self.assertIsNone(window('K601',bad))
