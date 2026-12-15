from unittest import TestCase
from s2r_waitstation.timing import stage

class Clock(TestCase):
    def at(self,t=1400,**kw):
        return stage(t+7000,'a',2,[dict(dict(ms=7000,station=2,action_id='a'),**kw)])
    def test_two_early_polls(self):
        for x in (800,1000):self.assertEqual(self.at(x),'wait')
    def test_inclusive_edges(self):
        for t in (0,1200,1319):self.assertEqual(self.at(t),'wait')
        for t in (1320,1400,1500):self.assertEqual(self.at(t),'due')
        for t in (-1,1501,3000,3001):self.assertEqual(self.at(t),'review')
    def test_ticket(self):
        for kw in [dict(station=1),dict(action_id='b'),dict(ms=True),dict(ms=7000.)]:
            self.assertEqual(self.at(**kw),'review')
    def test_old_shot(self):
        self.assertEqual(stage(0,'a',1,[]),'review')
        self.assertEqual(stage(1400,'a',1,[dict(ms=0,station=1,action_id='a'),{}]),'review')
    def test_basic_delay(self):
        self.assertEqual(self.at(),'due')
    def test_invalid_input(self):
        for ms in (True,1400.,None):
            self.assertEqual(stage(ms,'a',1,[dict(ms=0,station=1,action_id='a')]),'review')
