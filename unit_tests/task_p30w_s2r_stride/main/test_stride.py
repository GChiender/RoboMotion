import unittest
import numpy as np
from s2r_stride import windows as w
class Checks(unittest.TestCase):
    def test_parity(self):
        grid=np.arange(50,dtype=np.int64)*20_000_000+3_000_000_001
        q=w.grid(grid,1750)
        self.assertEqual(q[0],grid[0]-1750000000)
        self.assertEqual(q[-1],grid[-1]+10000000)
        np.testing.assert_array_equal(q[87:-1]+10000000,grid)
    def test_bad_clock(self):
        for x in [[0,1],[1,1],[0,20000000.,40000000.]]:
            with self.assertRaises(ValueError):w.grid(np.array(x),0)
    def test_lead(self):
        for lead in [-10,1,2.5,True]:
            with self.assertRaises(ValueError):w.grid(np.array([0,20000000]),lead)
    def test_quiet(self):
        for v,gyro,cmd,want in [(.049,.029,0,True),(.05,0,0,False),(0,.03,0,False),(0,0,.005,False)]:
            self.assertEqual(w.quiet(v,gyro,cmd,9.8),want)
    def test_past(self):
        xs=np.arange(110,dtype=np.int64)*2000000
        i=w.before(xs,180000000,100,4)
        self.assertEqual((xs[i][0],xs[i][-1]),(80000000,178000000))
        for t in [xs[:85],np.delete(xs,[65,66]),xs[::-1]]:
            with self.assertRaises(ValueError):w.before(t,180000000,100,4)
    def test_rotation(self):
        np.testing.assert_allclose(w.matrix(90,0)@np.array([0.,1.,0.]),[0.,0.,1.],atol=1.e-12)
        np.testing.assert_allclose(w.matrix(0,90)@np.array([0.,0.,1.]),[1.,0.,0.],atol=1.e-12)
    def test_transform(self):
        x=np.zeros((3,42))
        x[:,3]=1.
        x[:,7:10]=[1.,0.,0.]
        y=w.in_sensor(x,w.matrix(0,90))
        np.testing.assert_allclose(y[0,[3,4,5,6,7,8,9]],[.5**.5,0,.5**.5,0,0,0,1],atol=1.e-10)
        np.testing.assert_allclose(w.in_sensor(y,w.matrix(0,90).T),x,atol=1.e-11)
    def test_command(self):
        from s2r_contact.policy_closed import cycle
        u=np.array([[0.,0.,0.],[.81,.01,0.],[.5,.01,0.],[0.,0.,0.]])
        moving,fire=w.cycle(u)
        np.testing.assert_array_equal(moving,cycle(u)[0])
        np.testing.assert_array_equal(fire,cycle(u)[1])
        with self.assertRaises(ValueError):w.cycle(u*np.nan)
