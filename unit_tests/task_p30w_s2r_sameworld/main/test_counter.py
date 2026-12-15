import unittest
import numpy as np
class Counter(unittest.TestCase):
    def test_state_clock(self):
        from s2r_sameworld.audit import continuity
        z=np.arange(6*45,dtype='d').reshape(6,45)
        b=np.c_[[40,60,80,100,120],[3.24,3.26,3.28,3.3,3.32],z[1:]]
        self.assertEqual(continuity(40,z,b),5)
        for j in [0,1,2,35,46]:
            a=b.copy();a[3,j]+=.001
            with self.assertRaises(ValueError):continuity(40,z,a)
        with self.assertRaises(ValueError):continuity(40,z,b[1:])
    def test_revocation(self):
        from s2r_sameworld.audit import revoked
        v=np.zeros((60,20));v[:,0]=np.arange(60)*20;v[20:,18]=1
        a=np.zeros((60,3));q=a.copy();a[20:25,0]=1
        stop=np.r_[np.ones(29),np.zeros(31)]
        p=np.zeros((60,45));p[20:,1]=.005
        self.assertEqual(revoked(400,v,q,a,stop,p),(100,180,5.))
        for k in [20,48]:
            x=q.copy();x[k,1]=1.
            with self.assertRaises(ValueError):revoked(400,v,x,a,stop,p)
        with self.assertRaises(ValueError):revoked(400,v,q,a,stop[::-1],p)
