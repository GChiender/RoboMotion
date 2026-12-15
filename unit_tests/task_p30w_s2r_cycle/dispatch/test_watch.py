from pathlib import Path
import sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'Tools/p30w_motion'))
from s2r_cycle.dispatch_watch import GPTWatch


class WatchTest(unittest.TestCase):
    def test_boundary(self):
        w=GPTWatch()
        self.assertTrue(w.check(0,0))
        self.assertTrue(w.check(200,0))
        self.assertFalse(w.check(201,0))
        self.assertEqual(w.reason,'expired')
        self.assertFalse(w.check(400,400))
        self.assertEqual(w.reason,'expired')

    def test_explicit_disconnect(self):
        for flags in ({'gpt_ok':False},{'connected':False},{'gpt_ok':1},{'connected':None}):
            w=GPTWatch()
            self.assertFalse(w.check(0,0,**flags))
            self.assertFalse(w.check(200,200))

    def test_missing_future_and_forged(self):
        for tick,hb in [(0,None),(100,101),(True,0),(100,True),(-1,-1),(100.,10),(100,-5),(2**53,2**53)]:
            w=GPTWatch()
            self.assertFalse(w.check(tick,hb))
            self.assertFalse(w.check(200,200))

    def test_rewind(self):
        for tick,hb in [(200,99),(100,100),(99,99),(400,400)]:
            w=GPTWatch()
            self.assertTrue(w.check(100,100))
            self.assertFalse(w.check(tick,hb))
            self.assertFalse(w.check(500,500))
