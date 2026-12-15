from unittest import TestCase
from s2r_mapshift.epoch import EpochGate
from s2r_mapshift.epoch_current import decide_current

class Current(TestCase):
    def test_invisible_last_millisecond(self):
        g=EpochGate()
        for c in (0,100,200):g.frame(c+100,c,1,'open')
        # Closure occurs at 600 ms. The world changed after the last observation.
        self.assertEqual(decide_current(g,600,599,1,False)['decision'],'hold')
        self.assertEqual(decide_current(g,601,601,1,False)['decision'],'hold')
