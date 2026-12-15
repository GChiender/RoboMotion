import unittest
import numpy as np
from s2r_firstdiv.time_math import MS,slot,arrival,phase,detected,fire

class Arrival(unittest.TestCase):
    def setUp(self):
        self.t=np.array([0,10,20,30,40,50],dtype='i8')
        self.x=np.array([0,0,1,1,0,0])[:,None]
        self.q=np.array([7,15,23,34,45])
    def sample(self):return arrival(self.t,self.x,self.q,2)
    def test_index(self):self.assertEqual(self.sample()[0].tolist(),[0,1,2,3,4])
    def test_range(self):self.assertEqual(self.sample()[1:],(0,7))
    def test_equality(self):
        self.q[2]=22
        self.assertEqual(self.sample()[0][2],1)
        self.assertEqual(self.sample()[2],0)
    def test_same_value(self):
        self.x[:]=0
        self.assertEqual(self.sample()[1:],(-4,7))
    def test_tie(self):
        self.q[0]=2
        with self.assertRaises(ValueError):self.sample()
    def test_end(self):
        self.q[-1]=53
        with self.assertRaises(ValueError):self.sample()
    def test_bad(self):
        self.t[2]=0
        with self.assertRaises(ValueError):self.sample()
    def test_nonmonotone(self):
        self.q[1]=7
        with self.assertRaises(ValueError):self.sample()
    def test_bad_guard(self):
        with self.assertRaises(ValueError):arrival(self.t,self.x,self.q,-1)
    def test_limit(self):
        k,a,b=self.sample()
        for shift in (a,b):np.testing.assert_array_equal(self.x[k],self.x[arrival(self.t,self.x,self.q+shift,2)[0]])

class Grid(unittest.TestCase):
    def setUp(self):
        self.t=np.arange(0,3000,2,dtype='i8')*MS
        self.x=np.zeros((len(self.t),16,7))
        self.x[:,:,6]=(np.arange(len(self.t))%200)[:,None]
        self.x[:,0,0]=(np.arange(len(self.t))-3)//10
    def calc(self):return phase(self.t,self.x,2222*MS)
    def test_anchor(self):self.assertEqual(self.calc()[0],2226*MS)
    def test_index(self):self.assertEqual(self.calc()[1],1113)
    def test_slot(self):self.assertEqual(slot(self.t,np.array([2226,2236,2246])*MS,1113).tolist(),[1113,1118,1123])
    def test_clock(self):
        with self.assertRaises(ValueError):slot(self.t,np.array([2226,2235,2245])*MS,1113)
    def test_wrong(self):
        with self.assertRaises(ValueError):slot(self.t,np.array([2226,2236,2246])*MS,1116)
    def test_future(self):
        a=self.calc()
        self.x[1111:]=1
        self.assertEqual(self.calc(),a)
    def test_ff(self):
        a=self.calc()
        self.x[:,3,2]=np.arange(len(self.t))
        self.assertEqual(self.calc(),a)
    def test_cross(self):
        self.x[1080:1090,0,0]+=1
        with self.assertRaises(ValueError):self.calc()
    def test_short(self):
        with self.assertRaises(ValueError):phase(self.t,self.x,1995*MS)
    def test_counter(self):
        self.x[1080,2,6]=0.
        with self.assertRaises(ValueError):self.calc()
    def test_limited(self):
        self.x[:,:,0]=0
        with self.assertRaises(ValueError):self.calc()
    def test_gap(self):
        self.t[1040:]+=4*MS
        with self.assertRaises(ValueError):self.calc()
    def test_edge(self):
        z=detected(self.x)
        self.assertEqual(np.flatnonzero(z['leg'])[:3].tolist(),[3,13,23])
    def test_effort(self):
        self.x[4:,3,2]+=1
        self.assertEqual(np.flatnonzero(detected(self.x)['ff_only']).tolist(),[4])
    def test_wheel(self):
        self.x[4:,3,1]+=1
        self.assertEqual(np.flatnonzero(detected(self.x)['wheel']).tolist(),[4])
    def test_bad_fields(self):
        with self.assertRaises(ValueError):detected(self.x[:,:12])

class Schedule(unittest.TestCase):
    def setUp(self):self.runmask=np.array([False,False,False,True,True,True,False,False,False])
    def test_original(self):self.assertEqual(fire(self.runmask,'reset').tolist(),[1,0,1,1,0,1,1,0,1])
    def test_toggle(self):self.assertEqual(fire(self.runmask,'even').tolist(),[1,0,1,0,1,0,1,0,1])
    def test_also(self):self.assertEqual(fire(self.runmask,'extra').tolist(),[1,0,1,1,1,0,1,0,1])
    def test_unknown(self):
        with self.assertRaises(ValueError):fire(self.runmask,'missing')
    def test_wrong(self):
        with self.assertRaises(ValueError):fire(np.array([]),'reset')
