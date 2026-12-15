import unittest
from s2r_coasting import held,check,report
from s2r_coasting.trial import DEV

class Evidence(unittest.TestCase):
    def test_pairing(self):
        cfg,tasks,_=held.freeze()
        self.assertEqual(len(tasks),112)
        self.assertEqual(len(set(tasks)),112)
        for a,b in zip(tasks[::2],tasks[1::2]):
            self.assertEqual(a[::2],b[::2])
            self.assertEqual((a[1],b[1]),('base','long'))
            self.assertIn([a[0],a[2],'lookout'],cfg['U']['jobs'])
    def test_gate(self):
        rows=[dict(kind=k,site='U801',strategy='long',device=0,chosen=1,plan='holdout',post_review_nonzero=0)
              for k in held.freeze()[0]['U']['conditions']]
        self.assertEqual(report.gate('U801',rows),'OFFLINE_ONLY')
        self.assertEqual(report.gate('U801',rows[:-1]),'INCOMPLETE')
        self.assertEqual(report.gate('U801',rows+[rows[-1]]),'INCOMPLETE')
        rows[-1]['chosen']=0
        self.assertEqual(report.gate('U801',rows),'UNMARKED')
        rows[1]['chosen']=0
        self.assertEqual(report.gate('U801',rows),'LANE')
        rows[0]['chosen']=0
        self.assertEqual(report.gate('U801',rows),'EMPTY')
        rows[0]['device']=1
        self.assertEqual(report.gate('U801',rows),'EVIDENCE')
    def test_scope(self):
        row=dict(kind='avoid_clear',site='U802',strategy='long',device=0,chosen=1,plan='holdout',post_review_nonzero=0)
        self.assertEqual(report.gate('U802',[row]),'EMPTY_ONLY')
        self.assertEqual(report.gate('U801',[row]),'EVIDENCE')
        row['post_review_nonzero']=1
        self.assertEqual(report.gate('U802',[row]),'EVIDENCE')
    def test_rank(self):
        raw=[dict(strategy=k,site=s,chosen=0,steps=10,margin=1,end_ms=100) for s in DEV for k in ('x','y')]
        self.assertEqual(check.rank(raw,'xy')['mode'],'x')
        raw[1].update(chosen=1,margin=-1)
        self.assertEqual(check.rank(raw,'xy')['mode'],'y')
        with self.assertRaises(Exception):check.rank(raw[:-1],'xy')

class Agent(unittest.TestCase):
    def test_denied(self):
        from s2r_coasting.decision import request,run
        for site,q,reason in [('U801',[1.8,5.6,5.1],'HOME_HEADING'),('U801',[3,5.6,0],'HOME_POSITION'),
                               ('?',[],'UNKNOWN'),('U803',[1.8,5.6,float('nan')],'INVALID_POSE')]:
            v=request(site,q)
            self.assertFalse(v['device'] or v['started'])
            self.assertEqual(v['reason'],reason)
        with self.assertRaises(Exception):run('U802','left')
