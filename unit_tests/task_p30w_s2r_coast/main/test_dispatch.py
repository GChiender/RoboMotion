import unittest
from s2r_coast.decision import decide
from s2r_coast.verdict import paired

class Dispatch(unittest.TestCase):
    def setUp(self):
        self.full=[dict(site='S606',kind='avoid_'+k,plan='buffer',phase='empty' if k=='clear' else
            ('lane' if k.endswith(('slow','fast')) else 'unmarked'),chosen=1,device=0)
            for k in ('clear','plusslow','plusfast','minusslow','minusfast','left','right')]
    def test_no_device(self):
        self.assertEqual(decide('S606',self.full),'OFFLINE_ONLY')
        self.full[-1]['device']=1
        self.assertEqual(decide('S606',self.full),'EVIDENCE')
    def test_site(self):
        self.assertEqual(decide('S607',self.full),'EVIDENCE')
        self.assertEqual(decide('T732',[]),'INCOMPLETE')
    def test_empty(self):
        group=[dict(site='T701',kind='avoid_clear',plan='new',phase='empty',strategy=k,device=0,chosen=1)
               for k in ['straight','pulse','predict']]
        self.assertEqual(decide('T701',group),'EMPTY_ONLY')
        self.assertEqual(decide('T701',group[1:]),'INCOMPLETE')
    def test_pairing(self):
        r=dict(self.full[0],provider='gpt',arm='lookout',speed='0.0',slot='clear',side='1',reference='4400')
        self.assertEqual(paired(r,dict(r,chosen='0')),-1)
        for k,v in [('provider','hybrid'),('reference','4500'),('arm','test')]:
            with self.assertRaises(ValueError):paired(r,dict(r,**{k:v}))
