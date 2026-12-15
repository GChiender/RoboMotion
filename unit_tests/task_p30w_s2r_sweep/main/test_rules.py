import unittest
import numpy as np
from s2r_sweep import audit as a
from s2r_sweep.study import capped

class Geometry(unittest.TestCase):
    def test_new_world(self):
        c=dict(anchor=[1.8,5.6,0.],start=3200,side=-1,speed=.8,target=True,distance=2.8)
        x,y,p=a.truth(c,np.array([3199.5,3200,5700,8200,8200.5]))
        np.testing.assert_allclose(y[p],[7.6,5.6,3.6])
        np.testing.assert_allclose(x[p],[4.6]*3)
    def test_cap(self):
        self.assertEqual(capped('slow',(1.81,5.6),(1.8,5.6),[.2,0.,.3]),[.10,0.,.3])
        self.assertEqual(capped('slow',(2.21,5.6),(1.8,5.6),[.2,0.,.3]),[.2,0.,.3])
    def test_dock(self):
        self.assertTrue(a.admit(1,True,80.,5.,.70))
        for args in [(1,False,80.,5.,.70),(0,True,80.,5.,.70),(1,True,80.,5.01,.70),(1,True,80.1,-5.,.70),
                 (1,True,80.,5.,.66),(1,True,10.,-6.,.70),(1,True,10.,float('nan'),.70)]:
            self.assertFalse(a.admit(*args))
