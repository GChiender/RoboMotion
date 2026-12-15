import unittest
import numpy as np
from s2r_horizon import geometry,dwell,review
from s2r_horizon.trials import m
from pathlib import Path


class Rechecks(unittest.TestCase):
    def test_screen_boundary(self):
        self.assertEqual(review.verify_arm(0,'screen',True,[0,1.75,0,0,0],1),1)
        with self.assertRaises(ValueError):review.verify_arm(1,'screen',True,[0,1.75,0,0,0],1)
    def test_original(self):
        self.assertEqual(review.verify_arm(1,'prior',True,[0,1.75,0,0,0],1),1)
        self.assertEqual(review.verify_arm(0,'base',True,[0,1.75,0,0,0],1),0)
    def test_missing(self):
        with self.assertRaises(ValueError):review.verify_arm(1,'screen',False,[0,5,0,0,0],1)
    def test_tie(self):
        self.assertEqual(review.verify_arm(1,'screen',True,[0,4,4,0,0],1),1)
    def test_roundoff(self):
        v=np.zeros((40,3));v[0,0]=.1;v[20,0]=1e-15
        self.assertEqual(dwell.window(v,np.zeros(40),1),(1,39,False))
    def test_resume(self):
        v=np.zeros((40,3));v[8,0]=.1;v[34,0]=.3
        self.assertEqual(dwell.window(v,np.arange(40)//32,1),(9,25,True))
    def test_short_stop(self):
        v=np.zeros((25,3));v[0,0]=.1
        with self.assertRaises(ValueError):dwell.window(v,np.zeros(25),1)
    def test_birth(self):
        p=(Path.home() / 'Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/到位策略01/闭环/地图.json')
        maps=m.load(p)
        expanded,selected=geometry.extend(maps)
        self.assertEqual(len(maps),100)
        self.assertEqual(len(expanded),124)
        self.assertTrue(all(r['blocked_direct']>=2 for r in selected))
        self.assertEqual(set(expanded)-set(maps),set(geometry.FRESH))
        self.assertEqual(len({m['hash'] for m in expanded.values()}),124)

class Operator(unittest.TestCase):
    def test_catalog_request(self):
        from s2r_horizon import patrol
        self.assertEqual(patrol.request('P144'),('P144','hybrid','base'))
    def test_controllers(self):
        from s2r_horizon import patrol
        self.assertEqual(patrol.request('P33','GPTAgent','保守修正'),('P33','gpt','screen'))
    def test_rejects(self):
        from s2r_horizon import patrol
        for s in ['P49','P145','P121\n','P121/abc','../P01']:
            with self.assertRaises(ValueError):patrol.request(s)
    def test_unverified_site(self):
        from s2r_horizon import patrol
        with self.assertRaises(ValueError):patrol.request('P01','live','候选')

class Matched(unittest.TestCase):
    def item(self,k,step=3):
        return dict(step=step,inspect=0,target_x=3,target_y=2,heading=0,changed_ticks=0,previous=None,
            earlier_ticks=0,ms=k,x_mm=0,y_mm=0,err_mm=0,yaw_deg=0,stop_speed_mm_s=0,zero_slip_mm=0)
    def test_prior(self):
        from s2r_horizon.compare import effect
        a=self.item(5)
        self.assertEqual(effect(a,a)['region'],'before')
        with self.assertRaises(ValueError):effect(a,self.item(6))
    def test_mismatch(self):
        from s2r_horizon.compare import effect
        with self.assertRaises(ValueError):effect(self.item(5),self.item(5,4))
    def test_lagged(self):
        from s2r_horizon.compare import effect
        b=self.item(7)
        b['previous']=1
        self.assertEqual(effect(self.item(5),b)['lag'],2)
    def test_duplicate(self):
        from s2r_horizon.compare import compare
        p=dict(model='sr9',site='A',method='prior')
        with self.assertRaises(ValueError):compare([p,p],[])
