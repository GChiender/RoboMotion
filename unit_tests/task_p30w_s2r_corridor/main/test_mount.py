import unittest
import math
import numpy as np
from s2r_drift import watch
from s2r_corridor.mount import mount

scene=dict(size=[13,12],boxes=[[3,3,10,9,1.8]])
pose=np.array([1.4,6.,.48,1.,0.,0.,0.])

def measure():
    frame=watch.render(scene,-3180,pose,seed=871)
    value=watch.observe(-3080,watch.GeometryGate(scene),frame,[1.4,6.,0.])[2]
    return frame['depth_mm'],value

class Optics(unittest.TestCase):
    def test_flat(self):
        with mount(0):self.assertEqual(measure()[1]['reason'],'degenerate')

    def test_diagonal(self):
        with mount(45):
            result=measure()[1]
            self.assertEqual(result['reason'],'geometry_ok')
            self.assertLess(abs(result['yaw_rad']),.005)
            self.assertGreaterEqual(min(result['x_support'],result['y_support']),8)

    def test_no_state_change(self):
        old=pose.copy()
        original=measure()[0]
        with mount(45):self.assertFalse(np.array_equal(original,measure()[0]))
        np.testing.assert_array_equal(original,measure()[0])
        np.testing.assert_array_equal(pose,old)

    def test_clock(self):
        with mount(45):
            frame=watch.render(scene,100,pose,seed=871)
            info=watch.observe(80,watch.GeometryGate(scene),frame,[1.4,6.,0.])[2]
            self.assertEqual(info['reason'],'future')
            self.assertIsNone(info['yaw_rad'])

    def test_angle_wrap(self):
        a=math.pi-.001
        at=pose.copy()
        at[3:]=[math.cos(a/2),0,0,math.sin(a/2)]
        with mount(45):
            frame=watch.render(scene,100,at,seed=871)
            info=watch.observe(200,watch.GeometryGate(scene),frame,[1.4,6.,a])[2]
            self.assertTrue(info['safe_to_continue'])
            self.assertLess(abs(math.remainder(info['yaw_rad']-a,2*math.pi)),.005)

    def test_unsupported(self):
        for angle in (True,'45',float('nan'),-45):
            with self.assertRaises(ValueError):
                with mount(angle):pass

    def test_restore_on_exception(self):
        before=watch.render,watch.observe
        with self.assertRaises(LookupError):
            with mount(45):raise LookupError()
        self.assertEqual(before,(watch.render,watch.observe))
