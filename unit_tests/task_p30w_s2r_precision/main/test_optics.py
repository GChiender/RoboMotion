import unittest
import math
import numpy as np
from s2r_jointloop import land,land_camera
from s2r_corridor.mount import mount
from s2r_drift import watch
from s2r_precision import optics as lens

scene=dict(size=[13,12],boxes=[[3,3,10,9,1.8]])
pose=np.array([1.4,6.,.48,1.,0.,0.,0.])

def read(at=-3180,now=-3080):
    frame=watch.render(scene,at,pose,seed=871)
    return frame,watch.observe(now,watch.GeometryGate(scene),frame,[1.4,6.,0.])[2]

class Lens(unittest.TestCase):
    def test_fov(self):
        angles=np.degrees(np.arctan(lens.rays()))
        self.assertAlmostEqual(angles[0],-75.)
        self.assertEqual(len(angles),193)
        np.testing.assert_allclose(np.diff(angles),150./192)
    def test_range(self):
        z=np.full((2,193),8000,dtype=np.uint16)
        out=lens.clipped(z)
        self.assertEqual(out[0,0],0)
        self.assertEqual(out[0,-1],0)
        self.assertEqual(out[0,96],8000)
        self.assertTrue((z==8000).all())
        z[:,0]=2200
        self.assertEqual(lens.clipped(z)[0,0],2200)
    def test_identity(self):
        with mount(45):
            before,old=read()
            with lens.camera():
                frame,new=read()
                self.assertNotEqual(before['calibration'],frame['calibration'])
                self.assertFalse(np.array_equal(before['depth_mm'],frame['depth_mm']))
                self.assertEqual(new['reason'],'geometry_ok')
                self.assertAlmostEqual(new['yaw_rad'],0,delta=.005)
                self.assertLess(math.dist(new['xy_m'],[1.4,6.]),.005)
                self.assertEqual(new['age_ms'],100)
            self.assertTrue(np.array_equal(before['depth_mm'],read()[0]['depth_mm']))
    def test_cross_calibration(self):
        with mount(45):
            old=read()[0]
            with lens.camera():
                frame=read()[0]
                self.assertEqual(watch.observe(-3080,watch.GeometryGate(scene),old,[1.4,6.,0.])[2]['reason'],'bad_frame')
            self.assertEqual(watch.observe(-3080,watch.GeometryGate(scene),frame,[1.4,6.,0.])[2]['reason'],'bad_frame')
    def test_scope(self):
        key=watch.render,watch.observe,land.SLOPES,land_camera.SLOPES
        with self.assertRaises(ValueError):
            with mount(45),lens.camera():
                read()
                self.assertIs(land.SLOPES,key[2])
                self.assertIs(land_camera.SLOPES,key[3])
                self.assertEqual(land.CALIBRATION,'virtual-horizontal-dual-v1')
                self.assertEqual(land_camera.render(scene,0,pose)['calibration'],land.CALIBRATION)
                raise ValueError()
        for a,b in zip(key,(watch.render,watch.observe,land.SLOPES,land_camera.SLOPES)):
            self.assertIs(a,b)
    def test_bad_inputs(self):
        with mount(45),lens.camera():
            self.assertEqual(read(200,199)[1]['reason'],'future')
            self.assertEqual(read(100,251)[1]['reason'],'stale')
            frame=read()[0]
            frame['depth_mm'][:]=0
            self.assertEqual(watch.observe(-3080,watch.GeometryGate(scene),frame,[1.4,6.,0.])[2]['reason'],'sparse')
    def test_heading(self):
        yaw=math.pi-.005
        v=pose.copy()
        v[3:]=[math.cos(yaw/2),0.,0.,math.sin(yaw/2)]
        with mount(45),lens.camera():
            f=watch.render(scene,50,v,seed=871)
            info=watch.observe(150,watch.GeometryGate(scene),f,[1.4,6.,yaw])[2]
            self.assertTrue(info['safe_to_continue'])
            self.assertLess(abs(math.remainder(info['yaw_rad']-yaw,2*math.pi)),.005)
    def test_repeat_latches(self):
        with mount(45),lens.camera():
            frame=read(0,100)[0]
            guard=watch.Watch()
            for t in range(0,201,20):
                frame['stamp_ms']=t-100
                msg=watch.observe(t,watch.GeometryGate(scene),frame,[1.4,6.,0.]) if t in (100,200) else None
                self.assertEqual(guard.update(t,True,msg),'scan_repeat' if t==200 else None)
            self.assertEqual(guard.update(220,False),'scan_repeat')
