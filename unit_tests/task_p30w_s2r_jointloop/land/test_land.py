import unittest,math
import numpy as np
from s2r_jointloop.land import GeometryGate
from s2r_jointloop.land_camera import render

SCENE=dict(id='box',size=[9,7],boxes=[[4.,2.,4.5,5.,1.1]])
Q=[2.,3.5,.58,1.,0.,0.,0.]
POSE=(2.,3.5,0.)

class Depth(unittest.TestCase):
    def test_nearest_front_back_surface(self):
        f=render(SCENE,100,Q,noise=False)
        self.assertEqual(set(f),{'stamp_ms','depth_mm','calibration'})
        self.assertEqual(f['depth_mm'].shape,(2,193))
        self.assertEqual(tuple(f['depth_mm'][:,96]),(1750,1750))

    def test_above_low_box(self):
        q=Q.copy();q[2]=1.2
        self.assertEqual(render(SCENE,0,q,noise=False)['depth_mm'][0,96],6750)

    def test_quaternion_sign(self):
        a=render(SCENE,50,Q)
        b=render(SCENE,50,Q[:3]+[-1.,0.,0.,0.])
        self.assertTrue(np.array_equal(a['depth_mm'],b['depth_mm']))

class Geometry(unittest.TestCase):
    def setUp(self):
        self.g=GeometryGate(SCENE)
        self.f=render(SCENE,100,Q)

    def test_valid_and_latency(self):
        self.assertTrue(self.g.check(250,self.f,POSE,POSE)['allow'])
        self.assertFalse(self.g.check(251,self.f,POSE,POSE)['allow'])
        self.assertFalse(self.g.check(99,self.f,POSE,POSE)['allow'])

    def test_no_assumptions(self):
        for frame in [None,{},dict(self.f,depth_mm=np.zeros((2,193)))]:
            self.assertFalse(self.g.check(150,frame,POSE,POSE)['allow'])

    def test_offset_recovery(self):
        wrong=(2.065,3.48,.01)
        r=self.g.check(200,self.f,wrong,POSE)
        self.assertTrue(r['allow'])
        self.assertTrue(r['conflict'])
        self.assertFalse(r['safe_to_continue'])
        self.assertLess(math.dist(r['xy_m'],POSE[:2]),.009)
        self.assertLess(abs(r['yaw_rad']),.004)

    def test_wrong_arrival(self):
        r=self.g.check(200,self.f,(2.065,3.5,0.),(2.108,3.5,0.))
        self.assertFalse(r['allow'])
        self.assertGreater(r['error_m'],.08)

    def test_parallel_degenerate(self):
        narrow=dict(self.f,depth_mm=self.f['depth_mm'].copy())
        narrow['depth_mm'][:,:69]=0
        narrow['depth_mm'][:,123:]=0
        self.assertFalse(self.g.check(200,narrow,POSE,POSE)['allow'])
