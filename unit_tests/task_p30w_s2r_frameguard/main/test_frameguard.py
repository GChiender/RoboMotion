from unittest import TestCase
from s2r_frameguard.observer import Monitor

class Motion(TestCase):
    def seq(self,records):
        g=Monitor()
        return [g.add(i,t,x,0,yaw,h) for i,t,x,yaw,h in records]
    def loop(self,x=0,a=0):
        return self.seq([(i,100*i,x*i,a*i,(i,5)) for i in range(4)])
    def test_one_lens(self):
        self.assertEqual(self.loop(.01)[2],(2,1,2,True))
    def test_still(self):
        self.assertEqual(self.loop()[2],(2,0,0,False))
    def test_at_bound(self):
        self.assertFalse(self.loop(.001,.005)[2][-1])
    def test_yaw(self):
        self.assertTrue(self.loop(0,-.0051)[2][-1])
    def test_stale(self):
        v=self.seq([(i,i*100,.1*i,0,(5,6)) for i in (0,0,1,1)])
        self.assertFalse(any(x[-1] for x in v))
    def test_gap(self):
        v=self.seq([(i,i*100,.1*i,0,(5,6)) for i in (0,1,3,4,5)])
        self.assertEqual([x[-1] for x in v],[False]*4+[True])
    def test_persistent(self):
        v=self.seq([(i,i*100,.1*i,0,(i//3,i)) for i in range(5)])
        self.assertEqual(v[-1],(0,1,0,True))
    def test_time(self):
        with self.assertRaises(ValueError):self.seq([(1,500,0,0,(0,1)),(2,450,0,0,(1,2))])
    def test_nan(self):
        with self.assertRaises(ValueError):self.loop(float('nan'))
