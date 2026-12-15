import unittest
import numpy as np
from s2r_initial.autonomous import schedule,requests,score_key,STEP,MS

class History(unittest.TestCase):
    def setUp(self):
        self.t=np.arange(0,30000,20,dtype=np.int64)*MS
        self.c=np.zeros((len(self.t),3))
        self.c[280:300,0]=.5
        self.c[320:500,2]=1.
        self.c[800:1000,2]=-1.
        self.grid=self.t[310:570]
    def test_schedule(self):
        base=schedule(self.t,self.c,self.grid,self.grid[0],'reset',0)
        np.testing.assert_array_equal(base,self.grid)
        idle=schedule(self.t,self.c,self.grid,self.grid[0],'idle',0)
        self.assertEqual(idle[0],self.t[300])
        recent=schedule(self.t,self.c,self.grid,self.grid[0],'recent',0)
        self.assertEqual(recent[0],self.t[220])
    def test_continuous(self):
        a=schedule(self.t,self.c,self.grid,self.grid[0],'all',-7)
        b=schedule(self.t,self.c,self.t[790:1020]+6250,self.grid[0],'all',-7)
        np.testing.assert_array_equal(a,b[:len(a)])
        self.assertTrue(a[0]>=self.t[0])
        self.assertTrue(np.all(np.diff(a)==20*MS))
    def test_prefix(self):
        t=self.t[:400]
        y,idx=requests(self.t,self.c,t,1450000)
        changed=self.c.copy();changed[400:]=28
        val,ix=requests(self.t,changed,t,1450000)
        np.testing.assert_array_equal(val,y)
        self.assertTrue(np.all(self.t[idx[idx>=0]]<t[idx>=0]-1450000))
        self.assertEqual(idx[0],-1)
        self.assertEqual(y[0,0],0.)
    def test_rank(self):
        with self.assertRaises(ValueError):score_key({'D1':1.,'CL2':1.,'D2':0.})
