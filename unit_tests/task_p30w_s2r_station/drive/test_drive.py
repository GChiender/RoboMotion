import unittest
import numpy as np
from s2r_station.drive_math import torque, allocate, select, SCORE, GRID

class Rolling(unittest.TestCase):
    def test_rolling(self):
        w=np.array([0.,.15,-.15,100.])
        n=np.array([50.,100.,200.,0.])
        a=torque(w,n,2.)
        np.testing.assert_allclose(a,[0.,-.2/np.sqrt(2.),.4/np.sqrt(2.),0.])
        self.assertTrue(np.all(w*a<=0.))

    def test_lift(self):
        n=np.array([1.,2.,10.,5.])
        gap=np.array([-.01,1e-6,0.,-.005])
        np.testing.assert_array_equal(allocate(n,gap,'local'),[1.,0.,10.,5.])
        np.testing.assert_array_equal(allocate(n,gap,'mirror'),[0.,1.,5.,10.])
        np.testing.assert_array_equal(allocate(n,gap,'equal'),[4.,4.,4.,4.])

    def test_bad_input(self):
        with self.assertRaises(ValueError):
            allocate(-np.ones(4),np.zeros(4),'equal')
        with self.assertRaises(ValueError):
            allocate(np.ones(4),np.zeros(4),'air')
        with self.assertRaises(ValueError):
            torque(np.ones(4),np.ones(4),-1.)

    def test_rank(self):
        x=[dict(sequence='D1',mm=mm,first30_ms=None,**{k:loss for k in SCORE})
           for mm,loss in zip(GRID,[1.,2.,.8,.8,.4])]
        x[-1]['first30_ms']=0.
        winner,ratios=select(x[::-1])
        self.assertEqual(winner,1.)
        self.assertAlmostEqual(ratios[winner],.8)
        x[1]['sequence']='D2'
        with self.assertRaises(ValueError):
            select(x)
