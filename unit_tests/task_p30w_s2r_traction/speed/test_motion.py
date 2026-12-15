import unittest
import numpy as np
from s2r_traction.speed_motion import attach,parts,post

class Motion(unittest.TestCase):
    def test_split(self):
        base={'leak':np.ones((10,3))}
        p=parts(base)
        np.testing.assert_array_equal(p['xy']+p['z'],p['leak'])
        np.testing.assert_array_equal(p['z'][:,:2],0)
        np.testing.assert_array_equal(p['xy'][:,2],0)
    def test_dual(self):
        t=np.array([5,10,15,20])*1000000
        rx=np.array([8,11,12,23])*1000000
        c=np.array([6,13,20])*1000000
        s=np.array([9,14,22])*1000000
        m,q=attach(t,rx,c,s,5*10**6)
        np.testing.assert_array_equal(q,[0,1,2])
        self.assertEqual(sum(m),3)
    def test_post(self):
        t=np.arange(1000)*5000000
        c=np.arange(2500)*2000000
        im=np.zeros((1000,10)); im[:,2]=9.81
        st=np.zeros((2500,16,7));st[:,:,5]=4096
        st[c<1200000000,:,1]=1.
        self.assertEqual(post(t,im,c,st,10**9),1800000000)
        self.assertIsNone(post(t,im,c,st,45*10**8))
    def test_stop(self):
        t=np.arange(5)*5000000
        c=np.arange(40)*2000000
        m,q=attach(t,t,c,c,0,22000000)
        self.assertEqual(sum(m),12)
        self.assertEqual(q[-1],4)
