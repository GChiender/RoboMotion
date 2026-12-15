import unittest
import numpy as np
from s2r_arrival import contact_force as cf

class ForceTest(unittest.TestCase):
    def test_disk(self):
        self.assertAlmostEqual(cf.interval(3.,5.),4.)

    def test_disk_array(self):
        np.testing.assert_allclose(cf.interval(np.array([-3.,0.,4.]),5.),[4.,5.,3.])

    def test_boundary(self):
        self.assertEqual(cf.interval(-5.,5.),0.)

    def test_zero(self):
        self.assertEqual(cf.interval(0.,0.),0.)

    def test_negative_load(self):
        with self.assertRaises(ValueError):cf.interval(0.,-.1)

    def test_impossible_force(self):
        with self.assertRaises(ValueError):cf.interval(5.01,5.)

    def test_missing(self):
        with self.assertRaises(ValueError):cf.interval(float('nan'),1.)

    def test_axle_orientation(self):
        a,b=cf.directions(np.array([[0.,1.,0.]]),np.array([[0.,0.,-1.]]))
        np.testing.assert_array_equal(a,[[-1.,0.,0.]])
        np.testing.assert_array_equal(b,[[0.,-1.,0.]])

    def test_lateral_preserves_axle(self):
        axis=np.array([[.3,.9,.2]])
        lever=np.array([[.01,.03,-.10]])
        _,b=cf.directions(axis,lever)
        self.assertAlmostEqual(np.sum(axis*np.cross(lever,b)),0.)

    def test_singular(self):
        with self.assertRaises(ValueError):cf.directions(np.eye(3),np.eye(3))

    def test_shape(self):
        with self.assertRaises(ValueError):cf.directions(np.zeros((4,2)),np.eye(3))

    def test_torque(self):
        np.testing.assert_array_equal(cf.moments(np.array([[3.,0.,0.]]),np.array([[0.,-2.,0.]])),[[0.,0.,-6.]])

    def test_roll_pitch_grid(self):
        q=cf.grid()
        self.assertEqual(len(set(q)),17)
        self.assertEqual(len(q),17)
        self.assertTrue(all((-a,-b) in q for a,b in q))

    def test_solver(self):
        # The physics interpreter does not contain SciPy. Use the same local LP runner as verify.sh.
        from pathlib import Path
        import os,subprocess
        src=Path(__file__).resolve().parents[3]/'Tools/p30w_motion'
        env=dict(os.environ,PYTHONPATH=str(src))
        subprocess.run([str(Path.home()/'miniconda3/envs/isaaclab/bin/python'),'-B','-c',"""
import numpy as np
from s2r_arrival.contact_bounds import bound
# x+y=0, maximise x-y, |x|<=1 and |y|<=2 gives 2.
v,x,dual,err=bound([1.,-1.],[[1.,1.]],[-1.,-2.],[1.,2.])
np.testing.assert_allclose([v,err],[2.,0.],atol=1e-10)
np.testing.assert_allclose(x,[1.,-1.])
try:bound([1.],[[1.]],[2.],[3.])
except ValueError:pass
else:raise AssertionError('inadmissible lower bound')
"""],env=env,check=True,capture_output=True)
