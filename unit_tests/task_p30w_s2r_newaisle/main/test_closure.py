import unittest,math
from s2r_newaisle import closure as c
from s2r_newaisle.design import ARMS
def make():
    return [dict(site='V701',mode='hybrid',arm=x,device=0,trace=str(i+1)*64,route_sha='a'*64,
        tasks='b'*64,shape_sha256='c'*64,design='d'*64,qualified=1,panels=3,approvals=3,
        complete=1,unknown=0,restarts=1,docked=1,alarm_signed=0,passed=1,denied=0,stopped500=1,
        zero_overlap=1,cmd_overlap_ms=0.,body_overlap_ms=0.,gap_mm=1.,wall_m=1.,signed=35,steps=35,
        body_lead_ms=500.,cmd_lead_ms=600.,reason='complete',home_mm=20.) for i,x in enumerate(ARMS)]

class Vote(unittest.TestCase):
    def test_unanimous(self):
        self.assertEqual(c.merge(make())['approved'],1)
    def test_denial(self):
        for key,value in [('unknown',1),('cmd_overlap_ms',.5),('body_overlap_ms',.5),('alarm_signed',1),
                ('stopped500',0),('complete',0),('signed',33),('docked',0),('approvals',2),('gap_mm',0),
                ('wall_m',0),('reason','blocked'),('qualified',0),('restarts',0),('body_lead_ms',499.5)]:
            rows=make();rows[1][key]=value
            self.assertEqual(c.merge(rows)['rejected'],'4',key)
    def test_missing(self):
        with self.assertRaises(ValueError):c.merge(make()[:2])
    def test_wrong_receipt(self):
        for key,value in [('arm','0'),('site','V712'),('mode','gpt'),('device',1),('trace','1'*64),('tasks','e'*64),('route_sha','a'*63),('shape_sha256','f'*64),('design','9'*64)]:
            rows=make();rows[-1][key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):c.merge(rows)
    def test_invalid(self):
        for key,value in [('approvals',True),('signed',1.5),('body_overlap_ms',-1.),('cmd_lead_ms',float('nan')),('home_mm',float('inf'))]:
            rows=make();rows[-1][key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):c.merge(rows)
    def test_absent_exposure(self):
        rows=make();rows[0]['body_lead_ms']=None
        self.assertFalse(c.merge(rows)['approved'])
    def test_missing_site(self):
        rows=make();rows[1].update(reason='review',approvals=1,qualified=0,home_mm=None,complete=0)
        rows[0]['unknown']=1
        self.assertEqual(c.merge(rows)['rejected'],'0|4')
    def test_yaw(self):
        self.assertAlmostEqual(c.pose([1,2,.6,1,0,0,0],[1,2],math.pi*2)[1],0.)
        self.assertAlmostEqual(c.pose([1.1,2,.6,0,0,0,1],[1,2],math.pi)[0],100.)
        with self.assertRaises(ValueError):c.pose([1,2,.6,0,0,0,0],[1,2],0)

class Match(unittest.TestCase):
    def test_station_roundoff(self):
        goal=[0,[7.6,6.799999999999999],1.455,True]
        self.assertTrue(c.bound(goal,1,[7.6,6.8]))
        self.assertFalse(c.bound(goal,1,[7.6,6.80000001]))
        self.assertFalse(c.bound(goal,2,[7.6,6.8]))
        self.assertFalse(c.bound(goal[:3]+[False],1,[7.6,6.8]))
