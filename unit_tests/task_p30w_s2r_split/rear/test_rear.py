import unittest
import numpy as np
from s2r_interleave.repeat_sim import scene_view,Room,quantize
from s2r_split.rear import mean2,mean4,reference4

class Area(unittest.TestCase):
    def setUp(self):
        self.room=Room(dict(size=[9,12],boxes=[[4,5,5,6,2]]))
        self.q=np.array([3.,5.,.85,1.,0.,0.,0.])
    def test_two(self):
        expected=quantize(scene_view(self.room,self.q,1,None,2).reshape(54,2,96,2,3).mean((1,3)))
        self.assertTrue(np.array_equal(mean2(self.room,self.q,1),expected))
    def test_four(self):
        p=np.array([4.,5.])
        expected=quantize(scene_view(self.room,self.q,0,p,4).reshape(54,4,96,4,3).mean((1,3)))
        self.assertTrue(np.array_equal(mean4(self.room,self.q,0,p.tolist()),expected))
        self.assertTrue(np.array_equal(reference4(self.room,self.q,0,p),expected))
    def test_fixed(self):
        self.assertTrue(np.array_equal(mean4(self.room,self.q,0),mean4(self.room,self.q,0)))
    def test_invalid(self):
        for f in [mean2,mean4,reference4]:
            with self.assertRaises(ValueError):f(self.room,self.q,3)
            with self.assertRaises(ValueError):f(self.room,self.q*2,0)
            with self.assertRaises(ValueError):f(self.room,self.q,0,[1])

from s2r_split.rear_guard import summarize,repeat_span,timing

class Guard(unittest.TestCase):
    def records(self,moving=False):
        r=np.zeros((12,13))
        r[:,0]=np.arange(12)*60+4000
        r[:,1]=np.arange(12)+11
        r[:,2]=r[:,0]-100
        if moving:r[:,3]=np.arange(12)*.002
        r[:,10]=1
        return r

    def test_real_still(self):
        r=self.records()
        p=summarize(r,[(i,0) for i in range(12)])
        self.assertEqual(tuple(p[2,:]),(2,0,0,0,1,0,1))
        self.assertEqual(tuple(p[5,:]),(2,0,0,1,1,2,1))

    def test_moving(self):
        p=summarize(self.records(True),[(0,i) for i in range(12)])
        self.assertEqual(p[2,5],1)

    def test_recovered(self):
        p=summarize(self.records(),[(i,0 if i<6 else i) for i in range(12)])
        self.assertEqual((p[-1,3],p[-1,5]),(0,2))

    def test_period(self):
        for k in (2,3,4,7,8):
            p=summarize(self.records(),[(i,i%k) for i in range(12)])
            start=5 if k<=3 else k+2
            self.assertEqual((p[start-1,5],p[start,3],p[start,5]),(0,k,2))

    def test_lost_row(self):
        with self.assertRaises(ValueError):summarize(self.records(),[(1,1)]*11)
        with self.assertRaises(ValueError):summarize(self.records(),[(1,1)]*13)

    def test_span(self):
        self.assertEqual(repeat_span([2,0,0,0,0,1,0],2),(1,4))
        self.assertEqual(repeat_span([2,2],1),(0,1))

    def test_timing(self):
        r=self.records()
        self.assertEqual(timing(r,4,9),(300,20,0))
        r[5,1]+=1
        with self.assertRaises(ValueError):timing(r,4,9)

    def test_velocity(self):
        r=self.records(True)
        self.assertEqual(timing(r,3,8),(300,19,1))

    def test_fixed_patch(self):
        from unittest.mock import patch
        room=Room(dict(size=[9,12],boxes=[]))
        q=np.array([3.,5.,.85,1.,0.,0.,0.])
        with patch.object(Room,'frame',mean2):
            self.assertTrue(np.array_equal(room.frame(q,1),mean2(room,q,1)))

from s2r_split.rear_sight import geometry
from s2r_split.rear_faults import replacement

class Geometry(unittest.TestCase):
    def test_hits(self):
        room=Room(dict(size=[9,12],boxes=[]))
        q=np.array([3.,5.,.85,1.,0.,0.,0.])
        pixels,data=geometry(room,q,1)
        self.assertTrue(np.array_equal(pixels,room.frame(q,1)))
        self.assertEqual(data.shape,(54,96,5))
        self.assertEqual(data[27,48,0],-1)
        self.assertAlmostEqual(data[27,48,2],0.,8)
        self.assertFalse((data[:,:,0]>=0).any())

    def test_replay(self):
        a=np.arange(24).reshape(12,2)
        b=replacement(a,4,10,2)
        self.assertEqual(b.tolist(),[[8,9],[10,11],[8,9],[10,11],[8,9],[10,11],[8,9]])
        self.assertEqual(a[6,0],12)

    def test_invalid(self):
        a=np.arange(24).reshape(12,2)
        for x,y,n in [(4,12,2),(2,1,1),(4,7,0),(-1,7,3),(4,7,5)]:
            with self.assertRaises(ValueError):replacement(a,x,y,n)

from s2r_split.rear_sensitivity import perturb,longest
class Sensitivity(unittest.TestCase):
    def test_heading(self):
        q=np.array([[1.,2.,3.,1.,0.,0.,0.]])
        x=perturb(q,'yaw',90)
        self.assertTrue(np.allclose(x[0],(1.,2.,3.,.5**.5,0.,0.,.5**.5)))
        self.assertTrue(np.allclose(q[0],(1.,2.,3.,1.,0.,0.,0.)))

    def test_milli(self):
        a=np.zeros((6,7));a[:,3]=1.
        b=perturb(a,'z',5)
        self.assertTrue(np.allclose(b[:,2],.005))

    def test_rejected(self):
        with self.assertRaises(ValueError):perturb(np.zeros((2,7)),'angle',4)
        with self.assertRaises(ValueError):perturb(np.zeros((2,7)),'z',4)

    def test_adjacent(self):
        self.assertEqual(longest([1,1,1,2,1,1]),3)
        self.assertEqual(longest([2]),1)
