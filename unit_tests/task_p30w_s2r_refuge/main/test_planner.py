import unittest
from s2r_refuge import planner as p

class Checks(unittest.TestCase):
    scene=dict(id='X',size=[9,8],start=[1.2,4.],points=[[4.2,4.],[6.,5.],[6.,3.]],boxes=[])
    zone=[2.2,1.8,3.,6.2,1.]
    def test_detour(self):
        result=p.select(self.scene,self.zone)
        self.assertEqual(result['status'],'SIMULATE')
        self.assertEqual(result['cells'],[self.zone])
        self.assertTrue(p.allowed(self.scene,self.zone,result['legs']))
        self.assertFalse(p.allowed(self.scene,self.zone,p.route.itinerary(self.scene)))
    def test_reject(self):
        for z in [[0.,1.,4.,5.,1.],[2.2,0.,3.,8.,1.],None,[2.,3.,float('nan'),4.,1.],
                    [2.,1.,3.,8.1,1.],[2.,3.,1.,5.,1.]]:
            self.assertEqual(p.select(self.scene,z)['status'],'REVIEW')
    def test_empty_and_return(self):
        result=p.select(self.scene,self.zone)
        self.assertFalse(p.allowed(self.scene,self.zone,result['legs'][:-1]))
        self.assertFalse(p.allowed(self.scene,self.zone,[[]]*4))
    def test_pair(self):
        for i in range(501,533):
            s='R'+str(i)
            a,b=(p.world(s,side) for side in ('plus','minus'))
            self.assertEqual(a['start'],b['start'])
            self.assertEqual(a['side'],-b['side'])
            self.assertTrue(6000<=a['start']+a['at']<8400)
            self.assertFalse(p.world(s,'clear')['target'])
