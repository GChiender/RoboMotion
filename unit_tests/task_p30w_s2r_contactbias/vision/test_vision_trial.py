import unittest
import numpy as np
from s2r_contactbias.vision_trial import Rig,exercise,pulse,rod

class Challenge(unittest.TestCase):
    def setUp(self):
        clear={k:np.full((1,15),3600,np.uint16) for k in 'ab'}
        block={k:np.full((1,15),2600,np.uint16) for k in 'ab'}
        self.r=Rig('job',1000,clear,block,dict(a=clear['a'],b=block['b']))
    def test_short(self):
        for method,stop in [('single',-1),('sync',-1),('stagger',1040)]:
            self.assertEqual(pulse(self.r,method,1,10),stop)
    def test_edges(self):
        self.assertEqual(pulse(self.r,'stagger',1,9),-1)
        self.assertEqual(pulse(self.r,'stagger',0,1),1020)
        self.assertEqual(pulse(self.r,'stagger',19,2),1040)
    def test_static(self):
        self.assertEqual(exercise(self.r,'stagger','healthy_static')['stop_ms'],-1)
        self.assertGreater(exercise(self.r,'pixels','healthy_static')['stop_ms'],0)
    def test_joint(self):
        for condition in ('common_miss','full_relabel'):
            self.assertEqual(exercise(self.r,'stagger',condition)['stop_ms'],-1)
    def test_stalled(self):
        self.assertEqual(exercise(self.r,'relay','frozen')['stop_ms'],-1)
        self.assertEqual(exercise(self.r,'stagger','frozen')['stop_ms'],1020)
    def test_relabel(self):
        self.assertEqual(exercise(self.r,'single','relabeled')['stop_ms'],-1)
        self.assertEqual(exercise(self.r,'clock_a','relabeled')['stop_ms'],1020)
    def test_thin(self):
        self.assertEqual(exercise(self.r,'single','between')['stop_ms'],-1)
        self.assertEqual(exercise(self.r,'stagger','between')['stop_ms'],1040)
    def test_single_fault(self):
        self.assertEqual(exercise(self.r,'stagger','pause')['reason'],'missing')
        self.assertEqual(exercise(self.r,'stagger','late_close')['reason'],'late')
        self.assertEqual(exercise(self.r,'stagger','second_close')['reason'],'occupied')
    def test_tail(self):
        self.assertEqual(exercise(self.r,'stagger','loss_b')['restarts'],0)
    def test_margins(self):
        self.assertEqual(exercise(self.r,'stagger','jitter1')['reason'],'frozen')
        self.assertEqual(exercise(self.r,'tolerant','jitter1')['stop_ms'],-1)
        self.assertEqual(exercise(self.r,'tolerant','jitter3')['reason'],'frozen')
    def test_identical_packets_hidden_obstacle(self):
        from s2r_contactbias.vision_trial import produce,with_noise
        lag={'a':0,'b':10}
        for t in range(1000,1100,20):
            healthy=produce(self.r,'healthy_noise',t,lag)
            missed=produce(self.r,'common_miss',t,lag)
            for k in lag:
                a,b=healthy[k],missed[k]
                for field in ('view','capture','scope','hw','seq','ready'):
                    self.assertEqual(getattr(a,field),getattr(b,field))
                self.assertTrue(np.array_equal(with_noise(a,'healthy_noise',1000).data,
                                               with_noise(b,'common_miss',1000).data))
    def test_full_profile(self):
        for ph in range(20):
            for width in range(1,21):
                stamp=pulse(self.r,'stagger',ph,width)
                shots=[j for j in range(0,40,10) if ph<=j<ph+width]
                due=1000+min(20*((j+39)//20) for j in shots) if shots else -1
                self.assertEqual(stamp,due)
    def test_mismatched_projection_not_counted_as_detection(self):
        from dataclasses import replace
        other=replace(self.r,block=dict(a=self.r.block['a'],b=np.full((1,9),2600,np.uint16)))
        with self.assertRaises(ValueError):pulse(other,'stagger',1,10)
