from copy import deepcopy
from unittest import TestCase
from s2r_foresight.predict import suggest
from s2r_unseen.run import rooms
from s2r_unseen.rooms import geom

class MapTest(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.b=rooms()
    def setUp(self):
        self.m,self.c=[deepcopy(self.b[k]['Z426']) for k in ['maps','closures']]
    def test_avoid(self):
        before=deepcopy(self.c)
        new=suggest(self.m,self.c)
        self.assertEqual(new['action'],'EAST')
        self.assertEqual(self.c,before)
        self.assertTrue(geom.planner.allowed(self.m,self.c['reservation'],new['closure']['legs']))
        self.assertEqual(self.c['legs'][:2]+self.c['legs'][3:],new['closure']['legs'][:2]+new['closure']['legs'][3:])
        self.assertFalse(new['alternative'])
        self.assertTrue(any(s['leg']==3 and s['cam']==0 for s in new['hazards']))
    def test_blocked(self):
        self.m['boxes'].append([16.0,4.,17.,9.,1.5])
        new=suggest(self.m,self.c)
        self.assertEqual(new['action'],'REVIEW')
        self.assertIsNone(new['closure'])
    def test_invalid_goal(self):
        self.c['legs'][0][-1]=[0.,0.]
        self.assertEqual(suggest(self.m,self.c)['action'],'REVIEW')
    def test_no_id_or_label_logic(self):
        other=dict(self.m,id='Z401',label='x',family='unknown')
        self.assertEqual(suggest(other,self.c),suggest(self.m,self.c))
