import unittest,math
from s2r_passage.decision import review,precheck
from s2r_passage.phase_score import inside

class Config(unittest.TestCase):
    def test_no_mission(self):
        for value in (None,False,float('inf'),float('nan'),'0',[],360.00001):
            self.assertEqual(precheck('R501',value)['reason'],'INVALID_HEADING')
    def test_heading(self):
        for v in (-5,0,5,-360,360):
            self.assertEqual(precheck('R501',v),review('R501'))
        for v in (-5.00001,6,85.6,-85,354):
            x=precheck('R501',v)
            self.assertFalse(x['started'] or x['device'])
            self.assertEqual(x['reason'],'HOME_HEADING')
    def test_no_route(self):
        for s in ('R517','nonexistent'):
            self.assertEqual(precheck(s,80),review(s))
    def test_swept(self):
        self.assertTrue(inside(1.2,4.,0.,2.6,4.))
        self.assertFalse(inside(1.2,4.,math.pi/2,2.6,4.))
        self.assertTrue(inside(1.2,4.,math.pi/4,2.6,5.))
