from unittest import TestCase
from s2r_vantage import vision_clock as vis

class Queue(TestCase):
    def test_backlog(self):
        self.assertEqual(vis.complete([-50,0,12],[60,3,9]),[10,13,22])
    def test_bad(self):
        for t,s in (([0],[0]),([3,2],[1,1]),([1,2],[3]),([0],[1.8])):
            with self.assertRaises(ValueError):vis.complete(t,s)

class Margin(TestCase):
    def test_exact_tick(self):
        m=vis.MS
        for late in [0,1]:
            self.assertEqual(vis.slack([32*m,132*m],[70*m,108*m+late],[-4*m,96*m],[1200,1200]),[-late])
    def test_uncertainty_at_tick(self):
        m=vis.MS
        for g in [6*m,6*m+1]:
            self.assertEqual(vis.slack([32*m,132*m],[70*m,108*m],[-4*m,96*m],[g,1]),[0 if g==6*m else -20*m])

class Clock(TestCase):
    def tape(self,late):
        m=vis.MS
        t=[32*m,132*m,232*m,332*m,432*m]
        d=[80*m,108*m+late,60*m,60*m,60*m]
        return vis.replay(t,d,[x-36*m for x in t],[2200]*5,[(0,0)]*5,start=0,stop=540)[0]
    def test_fault_latched(self):
        before=self.tape(1)
        self.assertFalse(any(r[7] for r in before[:12]))
        self.assertEqual(before[12][8],'image_deadline')
        self.assertTrue(all(not x[6] and x[7] for x in before[12:]))
    def test_replacement_on_valid_tick(self):
        after=self.tape(0)
        self.assertEqual(after[12][1],1)
        self.assertFalse(any(x[7] for x in after))
        self.assertEqual(next(r[0] for r in after if r[6]),300)
    def test_alerts_only_after_delivery(self):
        m=vis.MS
        seq=vis.replay([32*m],[80*m],[-4*m],[1],[(0,1)],[(40*m,49*m)],start=0,stop=140)[0]
        self.assertEqual([r[0] for r in seq if r[9]],[100,120])
        self.assertEqual([r[0] for r in seq if r[1]>=0],[120])
    def test_bad_cue_rejected(self):
        with self.assertRaises(ValueError):
            vis.replay([2],[80],[0],[1],[(1,0)],[(81,82)])
