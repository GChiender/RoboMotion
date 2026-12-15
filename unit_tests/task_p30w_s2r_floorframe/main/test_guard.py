import unittest
from s2r_floorframe.guard import Watch
class Monitor(unittest.TestCase):
    def test_stable(self):
        w=Watch()
        for t in range(0,300,20):
            self.assertFalse(w.step(t,(t,False,False) if t%100==0 else None))
    def test_release(self):
        for p,c in [((0,True,False),'occupied'),((0,False,True),'uncertain'),((0,True,True),'uncertain'),((-100,False,False),'stale'),(None,'missing'),((100,False,False),'stale')]:
            w=Watch()
            self.assertFalse(w.step(0,p))
            self.assertFalse(w.step(20))
            for t in range(40,260,20):
                self.assertEqual(w.step(t,(t,False,False) if t%100==0 else None),c)
                self.assertEqual(w.stop,40)
    def test_duplicate(self):
        w=Watch()
        for t in range(0,140,20):self.assertFalse(w.step(t,(0,False,False) if t%100==0 else None))
        self.assertEqual(w.step(140),'stale')
    def test_timing(self):
        for t,p in [(0,None),(20,(20,True,True)),(40,None)]:
            w=Watch();w.step(0)
            with self.assertRaises(ValueError):w.step(t,p)
