import numpy as np
import unittest
from s2r_handoff.brake import Brake


class Contract(unittest.TestCase):
    def setUp(self):
        self.m=np.arange(96,dtype=float).reshape(16,6)
        self.m[-4:]=[0,0,0,0,12,60]
        self.q=np.arange(4,dtype=float)+20
        self.v=np.ones(4)*.15
        self.b=Brake('ramp')
        self.idle=np.zeros(3)

    def tick(self):
        return self.b.apply(self.idle,self.q,self.v,self.m)

    def test_immediate(self):
        self.b=Brake('lock')
        self.v[0]=1
        y=self.tick()
        self.assertTrue((y[-4:,3]==8).all())
        self.assertTrue((y[-4:,4]==5).all())

    def test_streak(self):
        for i in range(4):np.testing.assert_array_equal(self.tick(),self.m)
        self.v[2]=.15000001
        self.assertFalse(self.tick()[-4:,3].any())
        self.v[2]=-.15
        for i in range(4):self.tick()
        self.assertAlmostEqual(self.tick()[-1,3],.8)

    def test_interpolation(self):
        initial=self.m.copy()
        for i in range(16):
            y=self.tick()
            alpha=min(10,max(i-3,0))/10
            self.assertAlmostEqual(y[-1,3],8*alpha)
            self.assertAlmostEqual(y[-1,4],12-7*alpha)
            np.testing.assert_array_equal(y[:12],initial[:12])
            np.testing.assert_array_equal(y[-4:,[1,2,5]],initial[-4:,[1,2,5]])
            np.testing.assert_array_equal(self.m,initial)

    def test_keep_release_and_recapture(self):
        for i in range(17):self.tick()
        old=self.q.copy()
        self.q+=1
        np.testing.assert_equal(self.tick()[-4:,0],old)
        move=np.ones_like(self.m)
        np.testing.assert_equal(self.b.apply(np.array([0,0,-.005]),self.q,self.v,move),move)
        self.assertFalse(self.tick()[-4:,3].any())
        for i in range(5):self.tick()
        np.testing.assert_equal(self.tick()[-4:,0],self.q)

    def test_reference(self):
        self.b=Brake('base')
        for _ in range(20):np.testing.assert_array_equal(self.tick(),self.m)

    def test_bad_geometry(self):
        self.q=self.q[:3]
        with self.assertRaises(ValueError):self.tick()

    def test_bad_reading(self):
        self.v[2]=np.inf
        with self.assertRaises(ValueError):self.tick()

    def test_bad_target(self):
        self.m[-1,0]=.01
        with self.assertRaises(ValueError):self.tick()

    def test_bad_mode(self):
        with self.assertRaises(ValueError):Brake('other')
