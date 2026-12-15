import unittest
import numpy as np
from s2r_firstdiv.red_guard import View, Watch
from s2r_legspeed.sight_guard import combine, encode

def view(t=0,bad=(),hit=()):
    a=np.zeros(360,bool);b=a.copy()
    a[list(bad)]=True;b[list(hit)]=True
    return View(t,a,b)

class Sight(unittest.TestCase):
    def test_separate_axes(self):
        a,b,h,c=view(hit=[359]),view(),view(),view(hit=[0])
        self.assertEqual(combine(a,b,h,c),(0,False,False))
        self.assertEqual(combine(a,c,h,b),(0,True,False))
        self.assertEqual(combine(a,b,h,view(hit=[0,359])),(0,True,False))

    def test_blind(self):
        a,b=view(),view(bad=[0])
        self.assertEqual(combine(a,b,a,a),(0,False,False))
        for group in [(a,a,a,b),(b,b,a,a),(a,a,b,a)]:
            self.assertEqual(combine(*group),(0,False,True))

    def test_latch(self):
        for c,why in [(None,'missing'),(view(0),'stale'),(view(200),'stale'),
                      (view(100,[33]),'uncertain'),(view(100,hit=[2,3]),'occupied')]:
            watcher=Watch()
            for t in range(0,321,20):
                packet=combine(view(t),view(t),view(t),c if t==100 else view(t)) if not t%100 else None
                self.assertEqual(watcher.step(t,packet),why if t>=140 else '')
            self.assertEqual(watcher.stop,140)

    def test_tape(self):
        a=view()
        ms,bits=encode((a,a,a,None))
        self.assertEqual(ms,[0,0,0,-1])
        self.assertEqual(bits.shape,(4,2,45))
        self.assertTrue((bits[3,0]==255).all() and not bits[3,1].any())
        with self.assertRaises(ValueError):combine(a,a,a,view(bad=[0],hit=[0]))

    def test_forward_semicircle(self):
        base=view()
        for i in [61,90,270,299]:
            self.assertEqual(combine(base,base,base,view(bad=[i])),(0,False,True))
