import unittest
import numpy as np
from s2r_driveclock.steps import detect,steps,compare,MS

class Edge(unittest.TestCase):
    def setUp(self):
        self.start=1797045285269340447
        self.t=self.start+np.arange(-29,32,2,dtype='int64')*MS
        self.y=(self.t-self.start)/MS*.025
        self.u=np.zeros((len(self.t),4,6))
        self.u[:,:,4]=3
        self.u[self.t>self.start,:,1]=[.49999,-.5,.9,-.1]
    def call(self,d=1,h=16):return detect(self.t,self.y,self.start,d,h)
    def test_trend(self):
        self.assertIsNone(self.call())
    def test_crossing(self):
        self.y[self.t>=self.start+6*MS]-=.1
        self.assertIsNone(self.call())
        self.assertEqual(self.call(-1),(5.,7.,9.))
    def test_single(self):
        self.y[-9]+=1
        self.assertIsNone(self.call())
    def test_negative_control(self):
        self.y[self.t>=self.start+8*MS]+=.1
        self.assertIsNone(self.call(h=10))
        self.assertEqual(self.call(),(7.,9.,11.))
    def test_early(self):
        self.y[self.t>self.start]+=.3
        self.assertEqual(self.call(),(-1,1,3))
    def test_reject(self):
        for bad in [np.zeros_like(self.t),np.roll(self.t,1),self.t.astype(float),self.t+(self.t>self.start)*4*MS]:
            with self.assertRaises(ValueError):detect(bad,self.y,self.start,1)
        self.y[13]=np.nan
        with self.assertRaises(ValueError):self.call()
    def test_steps(self):
        self.assertEqual(steps(self.t,self.u,self.start-4*MS,self.start+25*MS),[(15,1),(15,2)])
    def test_exclusion(self):
        self.u[22:,1,2]=.01
        self.u[:15,2,4]=5
        self.assertEqual(steps(self.t,self.u,self.start-4*MS,self.start+25*MS),[])
    def test_bounds(self):
        self.assertEqual(compare((1,3,5),(3,5,7)),(2,-0.,4,'within'))
        self.assertEqual(compare((1,3,5),(5,7,9)),(4,2,6,'uncertain'))
        self.assertEqual(compare((9,11,13),(1,3,5)),(-8,-10,-6,'outside'))
        self.assertIsNone(compare(None,(0,1,2)))
