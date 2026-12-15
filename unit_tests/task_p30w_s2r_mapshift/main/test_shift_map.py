from unittest import TestCase
from s2r_mapshift.dispatch import review,EpochGate
from s2r_mapshift.world import layer
def triple():
    g=EpochGate()
    for t in [0,100,200]:g.frame(t+100,t,0,'open')
    return g
class Observe(TestCase):
    def test_last_ms(self):
        self.assertEqual(review(triple(),600,599,0,False,True)['decision'],'hold')
    def test_no_change(self):
        self.assertEqual(review(triple(),600,600,0,False,True)['decision'],'go')
    def test_one_revision(self):
        self.assertEqual(review(triple(),600,600,1,True,True)['decision'],'hold')
    def test_blink(self):
        self.assertEqual([layer('blink',t) for t in (399,400,499,500)],[0,1,1,2])
        self.assertEqual(review(triple(),600,600,2,False,True)['decision'],'hold')
    def test_no_replay(self):
        g=triple()
        self.assertEqual(review(g,600,500,0,False,True)['decision'],'hold')
        self.assertEqual(review(g,601,601,0,False,True)['decision'],'hold')
