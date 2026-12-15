import unittest
import numpy as np
from s2r_clearview.low import Layers,NAMES

class LayerTest(unittest.TestCase):
    def setUp(self):
        self.ref=np.full((96,160),6,np.float32)
        self.det=Layers(self.ref,0)

    def image(self,x,h=.55):
        im=self.ref.copy()
        im[44:52,x-4:x+4]-=h
        return im

    def votes(self,t,x,h=.55):
        im=self.image(x,h)
        out=self.det.sample(t,im)
        np.testing.assert_array_equal(im,self.image(x,h))
        return [out[k]['warning'] for k in NAMES]

    def test_center(self):
        self.assertEqual(self.votes(0,80),[0,1,1,0])
        self.assertEqual(self.votes(50,80,.30),[0,0,1,0])
        self.assertEqual(self.votes(100,80,.18),[0,0,0,0])

    def test_both_sides(self):
        for near,sign in [(23,1),(137,-1)]:
            self.setUp()
            signals=[self.votes(t*50,near+sign*t)[3] for t in range(4)]
            self.assertEqual(signals,[0,0,0,1])

    def test_with_robot_center(self):
        for t in range(4):
            im=self.image(80,.75)
            im[44:52,19+t:27+t]-=.55
            r=self.det.sample(t*50,im)
        self.assertEqual(r['high95_side20']['warning'],1)
        self.assertEqual(r['all20']['quality'],'uncertain')

    def test_no_inward(self):
        for columns,times in [([22]*4,[0,50,100,150]),([30,29,28,27],[0,50,100,150]),
                              ([20,21,22,23],[0,50,150,200]),([70,71,72,73],[0,50,100,150])]:
            self.setUp()
            self.assertEqual([self.votes(t,c)[3] for t,c in zip(times,columns)],[0]*4)

    def test_lost_center(self):
        for i in range(4):
            self.votes(i*50,33+i)
        self.assertEqual(self.votes(200,80)[3],0)

    def test_high(self):
        self.assertEqual(self.votes(50,80,1.7),[1]*4)

    def test_invalid(self):
        self.votes(50,80)
        with self.assertRaises(ValueError):self.votes(50,80)
        im=self.ref.copy()
        im[4,5]=np.nan
        with self.assertRaises(ValueError):self.det.sample(100,im)

from s2r_clearview.low_run import overlap
from s2r_clearview.depth import HeightObserver

class TimingTest(unittest.TestCase):
    def test_exact_overlap(self):
        seq=[dict(begin_ms=100,end_ms=180,state='alarm'),
             dict(begin_ms=180,end_ms=200,state='uncertain'),
             dict(begin_ms=200,end_ms=300,state='alarm')]
        self.assertEqual(overlap(seq,125.5,240),94.5)
        self.assertEqual(overlap(seq,180,200),0)
        self.assertEqual(overlap(seq,100,300),180)
        with self.assertRaises(ValueError):overlap(seq,99,200)
        with self.assertRaises(ValueError):overlap(seq,200,301)

    def test_old_parity(self):
        ref=np.full((96,160),6,np.float32)
        for deg in (0,50):
            old=HeightObserver(ref,deg,(.004,.039))
            new=Layers(ref,deg,(.004,.039))
            for j in range(96):
                im=ref.copy()
                y=(j//16)*15
                im[y:y+8,j:j+8]-=1.7
                self.assertEqual(old.sample(50*j,im),new.sample(50*j,im)['high95'])

from s2r_clearview.low_follow import Follow

class FollowTest(unittest.TestCase):
    def setUp(self):
        self.ref=np.full((96,160),6,np.float32)
        self.f=Follow(self.ref,0)

    def sample(self,t,x):
        im=self.ref.copy()
        if x is not None:im[44:52,x-4:x+4]-=.55
        return self.f.sample(t,im)['follow20']['warning']

    def start(self):
        for i in range(4):self.sample(i*50,28+i)

    def test_continue(self):
        self.start()
        for i in range(4,53):
            self.assertEqual(self.sample(i*50,28+i),1)

    def test_reacquire_without_filling(self):
        self.start()
        for i in range(4,29):self.assertEqual(self.sample(i*50,None),0)
        self.assertEqual(self.sample(1450,80),1)

    def test_expire(self):
        self.start()
        for i in range(4,30):self.assertEqual(self.sample(i*50,None),0)
        self.assertEqual(self.sample(1500,80),0)

    def test_drop(self):
        self.start()
        self.assertEqual(self.sample(250,80),0)
