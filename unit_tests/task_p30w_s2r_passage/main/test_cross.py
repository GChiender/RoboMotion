import unittest
from s2r_impact.scene import cross as old
from s2r_passage.field import cross
class FullLength(unittest.TestCase):
    def test_length(self):
        for sign in (1,-1):
            for v,d in ((.8,5000),(1.25,3200)):
                c=dict(anchor=[1.2,4.,0.],kind='sudden',side=sign,distance=1.4,start=3010,target=True,speed=v)
                def at(t):return cross(c,True,t+c['start'])
                self.assertIsNone(at(-1))
                self.assertEqual(at(0),(2.5999999999999996,4-2*sign))
                self.assertEqual(at(d//2)[1],4)
                self.assertEqual(at(d)[1],4+2*sign)
                self.assertIsNone(at(d+.5))
                self.assertIsNone(cross(c,None,c['start']))
    def test_old(self):
        c=dict(anchor=[1.2,4.,0.],kind='sudden',side=1,distance=1.4,start=3347,target=True,speed=0.)
        for u in [0,20,1440,2540,3000,3980]:self.assertEqual(cross(c,True,3347+u),old(c,True,3347+u))
    def test_sensor(self):
        from s2r_passage.field import free
        p=(0.,0.,0.)
        self.assertTrue(free([],False,p,(1.,1.11)))
        self.assertFalse(free([],True,p,(1.,1.11)))
        for wide in (True,False):
            self.assertFalse(free([],wide,p,(1.,0.)))
            self.assertTrue(free([[.3,-.2,.4,.2,1.]],wide,p,(1.,0.)))
            self.assertTrue(free([],wide,p,None))
            self.assertTrue(free([],wide,p,(3.41,0.)))
    def test_schedule(self):
        from s2r_passage.study import scenarios
        from s2r_passage.field import LEAD
        self.assertEqual(len(list(scenarios('direct'))),9)
        self.assertEqual(len(list(scenarios('avoid'))),7)
        for v in LEAD:self.assertAlmostEqual(-2+LEAD[v]*v/1000.,-.84)
