import numpy as np, math,unittest
from s2r_arrival.drift import controller

class Yaw(unittest.TestCase):
    def setUp(self):
        self.rx=controller(32,0)("ramp")
    def step(self,angle,goal=0,cmd=0,pos=13.,offset=0.):
        mit=np.zeros((16,6));mit[-4:,4:]=[5.,60.]
        u=np.array([cmd,0,0.])
        self.rx.observe(offset,0,math.radians(angle),[0,0],math.radians(goal))
        out=self.rx.apply(u,np.full(4,pos),np.zeros(4),mit)
        self.assertTrue(np.array_equal(out[:-4],mit[:-4]))
        self.assertTrue(np.array_equal(out[-4:,[0,1,3,4,5]],mit[-4:,[0,1,3,4,5]]))
        return out[-4:,2]
    def test_drift(self):
        self.step(0)
        np.testing.assert_allclose(self.step(-3.6),[-.12,.12,-.12,.12])
    def test_early(self):
        self.rx=controller(32,0,3.5,2)("ramp")
        self.step(1.55)
        np.testing.assert_allclose(self.step(3.6),[.12,-.12,.12,-.12])
    def test_sign(self):
        self.step(0)
        np.testing.assert_allclose(self.step(3.6),[.12,-.12,.12,-.12])
    def test_small(self):
        self.step(0)
        for t in [3.49999,3.5]:
            np.testing.assert_equal(self.step(t),np.zeros(4))
    def test_wrapped(self):
        self.step(179,179)
        np.testing.assert_equal(self.step(-179,179),np.zeros(4))
        np.testing.assert_allclose(self.step(-177,179),[.12,-.12,.12,-.12])
    def test_not_near(self):
        self.step(-3.01)
        np.testing.assert_equal(self.step(-10),np.zeros(4))
    def test_reset(self):
        self.step(0)
        self.step(5)
        np.testing.assert_equal(self.step(5,cmd=.01),np.zeros(4))
        np.testing.assert_equal(self.step(5,goal=5),np.zeros(4))
    def test_original_goal(self):
        self.step(0,goal=0)
        np.testing.assert_allclose(self.step(5,goal=6),[.12,-.12,.12,-.12])
    def test_limit(self):
        self.step(0)
        out=np.array([self.step(5) for _ in range(20)]+[self.step(-5) for _ in range(20)])
        self.assertLessEqual(abs(np.diff(out,axis=0)).max(),.1200001)
        self.assertLessEqual(abs(out).max(),1.2)
        self.assertAlmostEqual(out[-1,0],-1.2)
    def test_heading_required(self):
        with self.assertRaises(ValueError):self.step(float('nan'))
    def test_unregistered(self):
        for param in [(20,0),(32,1),(32,0,3.5,5)]:
            with self.assertRaises(ValueError):controller(*param)
    def test_independent_rebuild(self):
        from s2r_arrival.drift_score import reconstruct
        self.rx=controller(32,0,3.5,2)("ramp")
        data=np.zeros((60,20))
        data[:,4]=np.deg2rad(np.linspace(0,8,len(data)))
        data[:,2]=np.linspace(0,.065,len(data))
        vals=np.array([self.step(math.degrees(v[4]),offset=v[2]) for v in data])
        np.testing.assert_allclose(reconstruct(np.zeros((len(vals),4)),data,[0,0],0,32,0,3.5,2),vals,rtol=0,atol=1.e-11)
    def test_rebuild_invalid(self):
        from s2r_arrival.drift_score import trigger
        for inputs in [[],[np.inf],[np.nan]]:
            with self.assertRaises(ValueError):trigger(inputs,0)
