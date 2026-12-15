import math,unittest
from s2r_drift import yaw

def pose(h=0.):return [0.,0.,.55,math.cos(h/2),0.,0.,math.sin(h/2)]

class TestCommand(unittest.TestCase):
    def test_no_permission(self):
        for h in [0.,.03,.5]:
            for enabled,d in [(False,.1),(True,.01),(True,.22)]:
                a=(pose(),[d,0.],h,enabled)
                self.assertEqual(yaw.adjust(*a,'firm'),yaw.BASE(*a))
    def test_margin(self):
        for h in [.03,-.03]:
            a=(pose(-h),[.1,0.],0.,True)
            old=yaw.BASE(*a);out=yaw.adjust(*a,'soft')
            self.assertEqual(old[:2],out[:2])
            self.assertAlmostEqual(out[2]-old[2],math.copysign(.06,h))
    def test_wrap(self):
        a=(pose(math.pi-.025),[-.15,0.],-math.pi+.005,True)
        self.assertGreater(yaw.adjust(*a,'firm')[2],yaw.BASE(*a)[2])
    def test_limits(self):
        for h in [0.,.01,1.,2.]:
            a=(pose(-h),[.1,0.],0.,True)
            self.assertEqual(yaw.adjust(*a,'ease'),yaw.BASE(*a))
        self.assertLessEqual(abs(yaw.adjust(pose(-.1),[.08,0.],0.,True,'firm')[2]),.65)
