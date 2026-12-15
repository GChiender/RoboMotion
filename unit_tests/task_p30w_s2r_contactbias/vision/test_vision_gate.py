import unittest
import numpy as np
from dataclasses import replace
from s2r_contactbias.vision_gate import Guard,Image

class TestGate(unittest.TestCase):
    def setUp(self):
        self.data=np.full((1,8),3600,np.uint16)
        self.g=Guard('x',100,{'a':0,'b':10},{'a':self.data.shape,'b':self.data.shape})
    def inputs(self,t):
        return {k:Image('x',k,x,x,x//20,x+20,self.data) for k,x in [('a',t-20),('b',t-30)]}
    def test_healthy_static(self):
        for t in range(120,1000,20):self.assertEqual(self.g.advance(t,self.inputs(t)),'continue')
    def test_pause(self):
        self.assertEqual(self.g.advance(120,{}),'stop')
        self.assertEqual(self.g.reason,'missing')
        self.assertEqual(self.g.advance(140,self.inputs(140)),'hold')
    def test_stuck(self):
        seq=self.inputs(120)
        seq['a']=replace(seq['a'],hw=80,seq=4)
        self.assertEqual(self.g.advance(120,seq),'stop')
        self.assertEqual(self.g.reason,'frozen')
    def test_late(self):
        seq=self.inputs(120)
        seq['b']=replace(seq['b'],ready=111)
        self.assertEqual(self.g.advance(120,seq),'stop')
        self.assertEqual(self.g.reason,'late')
    def test_future(self):
        seq=self.inputs(120)
        seq['a']=replace(seq['a'],ready=121)
        self.assertEqual(self.g.advance(120,seq),'stop')
        self.assertEqual(self.g.reason,'missing')
    def test_witness(self):
        self.data[0,1]=2600
        self.assertEqual(self.g.advance(120,self.inputs(120)),'stop')
        self.assertEqual(self.g.reason,'occupied')
    def test_deadline_instant(self):
        p=self.inputs(120)
        p['a']=replace(p['a'],ready=119)
        self.assertEqual(self.g.advance(120,p),'continue')
    def test_ignore_future(self):
        class Trap:
            def __getattribute__(self,k):raise AssertionError(k)
        p=self.inputs(120)
        p['a']=replace(p['a'],ready=121,data=Trap())
        self.assertEqual(self.g.advance(120,p),'stop')
        self.assertEqual(self.g.reason,'missing')
    def test_stuck_fields(self):
        for key,value in [('hw',90),('seq',4),('view','b'),('scope','bad'),('seq',True),
                          ('data',np.zeros((1,2),dtype=np.uint16))]:
            self.setUp()
            p=self.inputs(120)
            p['a']=replace(p['a'],**{key:value})
            self.assertEqual(self.g.advance(120,p),'stop')
    def test_reallocated_counter(self):
        g=Guard('x',100,{'a':0},{'a':self.data.shape},origin={'a':31})
        p=self.inputs(120)
        p['a']=replace(p['a'],seq=36)
        self.assertEqual(g.advance(120,p),'continue')
        p=self.inputs(140)
        p['a']=replace(p['a'],seq=36)
        self.assertEqual(g.advance(140,p),'stop')
    def test_calibrated_error(self):
        g=Guard('x',100,{'a':0},{'a':self.data.shape},'clock2')
        p=self.inputs(120)
        p['a']=replace(p['a'],hw=98)
        self.assertEqual(g.advance(120,p),'continue')
        p=self.inputs(140)
        p['a']=replace(p['a'],hw=117)
        self.assertEqual(g.advance(140,p),'stop')
    def test_identity_and_timing(self):
        with self.assertRaises(ValueError):Guard('x',100,{'a':0,'b':25},{'a':self.data.shape})
        with self.assertRaises(ValueError):Guard(' ',100,{'a':0},{'a':self.data.shape})
    def test_invalid_pixels_policy(self):
        g=Guard('x',100,{'a':0},{'a':self.data.shape},'pixels')
        p=self.inputs(120)
        p['a']=replace(p['a'],data=None)
        self.assertEqual(g.advance(120,p),'stop')
    def test_no_revive_wrong_map(self):
        self.assertEqual(self.g.advance(120,self.inputs(120),revision=2),'stop')
        self.assertEqual(self.g.advance(140,self.inputs(140)),'hold')
    def test_no_revive_missing_pose(self):
        self.assertEqual(self.g.advance(120,self.inputs(120),valid=False),'stop')
        self.assertEqual(self.g.advance(140,self.inputs(140)),'hold')
