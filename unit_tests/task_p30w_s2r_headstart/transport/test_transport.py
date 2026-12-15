from unittest import TestCase
import numpy as np
from s2r_headstart.transport import order

class Times(TestCase):
    def test_two_sides(self):
        self.assertEqual(order('C',[(80,40),(110,102)]),[(40,0,1),(80,0,0),(102,1,1),(110,1,0)])

    def test_join(self):
        self.assertEqual(order('A',[(10,30),(15,45)]),[(30,0,0),(30,0,1),(45,1,0),(45,1,1)])

    def test_inversion(self):
        with self.assertRaises(ValueError):order('B',[(11,13),(12,12)])

    def test_cross_pair(self):
        self.assertEqual(order('C',[(12,2),(14,4)]),[(2,0,1),(4,1,1),(12,0,0),(14,1,0)])

from s2r_headstart.transport import resize,flip,decode
import cv2,hashlib

class Pixels(TestCase):
    def setUp(self):
        x=np.zeros((720,1280,3),dtype='u1')
        x[:,:320,2]=245
        self.jpeg=cv2.imencode('.jpg',x)[1].tobytes()

    def test_rgb(self):
        x=decode(self.jpeg,hashlib.sha256(self.jpeg).hexdigest())
        self.assertGreater(int(x[100,10,0]),240)
        self.assertEqual(int(x[100,10,2]),0)

    def test_wrong_digest(self):
        with self.assertRaises(ValueError):decode(self.jpeg,'0'*64)

    def test_mirror_size(self):
        x=np.arange(720*1280*3,dtype='u1').reshape(720,1280,3)
        observed=flip(resize(x))
        self.assertEqual(observed.shape,(320,576,3))
        self.assertTrue(observed.flags.c_contiguous)
        np.testing.assert_array_equal(observed,cv2.resize(x,(576,320),interpolation=cv2.INTER_AREA)[:,::-1])

from s2r_headstart.transport_stats import headroom

class Headroom(TestCase):
    def test_ordered(self):
        self.assertEqual(headroom(10,40,25,30),10)

    def test_still_busy(self):
        self.assertEqual(headroom(10,40,45,30),0)

    def test_late_first_decode(self):
        self.assertEqual(headroom(10,40,30,65),0)

    def test_clock_inversion(self):
        with self.assertRaises(ValueError):headroom(10,40,30,5)

from s2r_headstart.transport_stats import bracket

class Alignment(TestCase):
    def setUp(self):
        self.t=np.array([12,17,22,35,40],dtype=np.int64)*1000000
        self.h=np.array([212,217,241,245,248],dtype=np.int64)*1000000

    def test_causal(self):
        self.assertEqual(bracket(self.t,self.h,18000000,230000000),(1,2,True,False))

    def test_too_old(self):
        self.assertEqual(bracket(self.t,self.h,24000000,235000000),(1,3,True,False))

    def test_board_interruption(self):
        self.assertEqual(bracket(self.t,self.h,24000000,247000000),(2,3,True,False))

    def test_after_last(self):
        self.assertEqual(bracket(self.t,self.h,52000000,249000000),(4,None,False,False))

    def test_exact(self):
        self.assertEqual(bracket(self.t,self.h,17000000,217000000),(1,1,True,True))

from s2r_headstart.transport_stats import acceleration

class Bound(TestCase):
    def test_gate_clips_decode(self):
        self.assertEqual(acceleration(30,10,7,0),0)

    def test_previous_benefit(self):
        self.assertEqual(acceleration(30,10,7,9),9)

    def test_earlier_not_later(self):
        self.assertEqual(acceleration(5,9,11,15),15)

    def test_no_gate(self):
        self.assertEqual(acceleration(25,7,0,40),7)

from s2r_headstart.transport_stats import releases

class Barriers(TestCase):
    def test_limit_then_delay(self):
        self.assertEqual(releases(33,(8,14),(15,18),(None,7)),(27,33))

    def test_preserve_late_side(self):
        self.assertEqual(releases(33,(8,14),(32,31),(31,None)),(39,31))

    def test_no_early_release(self):
        with self.assertRaises(ValueError):releases(18,(20,10),(19,12),(None,None))

from s2r_headstart.transport_results import validate

class Bench(TestCase):
    def setUp(self):
        self.r=dict(run=1,arm='C',clip='D',source=105,index=5,image=100,side=0,
            rx=10,due=10,submit=12,begin=15,decoded=18,prepared=22,joined=35,ready=38,pixels='a'*64)

    def test_correct(self):
        self.assertTrue(validate(self.r,'C',10,20))

    def test_premature(self):
        self.r['begin']=8
        with self.assertRaises(ValueError):validate(self.r,'C',10,20)

    def test_same_arrival(self):
        self.r.update(arm='B')
        with self.assertRaises(ValueError):validate(self.r,'B',10,20)

    def test_incomplete_pair(self):
        with self.assertRaises(ValueError):validate(self.r,'C',10,42)

from s2r_headstart.transport_note import journal

class Journal(TestCase):
    def test_status(self):
        self.assertTrue(journal([dict(event=k,epoch=1) for k in ('format','stream_end','recording_stopped')]))

    def test_gap(self):
        self.assertFalse(journal([dict(event=k,epoch=1) for k in ('format','sequence_gap','stream_end','recording_stopped')]))

    def test_epoch(self):
        self.assertFalse(journal([dict(event=k,epoch=i) for i,k in enumerate(('format','stream_end','recording_stopped'))]))
