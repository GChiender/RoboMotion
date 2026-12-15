import unittest

import numpy as np
from s2r_impulse.hold import isolate,share,crossing


class WheelHold(unittest.TestCase):
    def setUp(self):
        self.u=np.zeros((5,16,6))
        self.u[:,:,5]=60
        self.u[:,:12,3]=500
        self.u[:,12:,4]=5.
        self.u[:,12:,2]=.01
        self.start=self.u[0].copy()
        self.u[:,:12,0]=np.arange(1.,6.)[:,None]

    def test_H2_isolated(self):
        out=isolate(self.u,self.start,5)
        np.testing.assert_array_equal(out[:,4:8,0],0)
        np.testing.assert_array_equal(out[:,:4],self.u[:,:4])
        np.testing.assert_array_equal(out[:,8:12],self.u[:,8:12])
        np.testing.assert_array_equal(out[:,12:,2],0)
        np.testing.assert_array_equal(self.u[:,12:,2],.01)
        self.assertFalse(np.shares_memory(self.u,out))

    def test_H2_replay(self):
        np.testing.assert_array_equal(isolate(self.u,self.start,15),self.u)
        x=isolate(self.u,self.start,8)
        np.testing.assert_array_equal(x[:,:12,0],0)
        np.testing.assert_array_equal(x[:,12:],self.u[:,12:])

    def test_H2_no_leak(self):
        for col,v in [(1,.1),(3,.1),(4,3.)]:
            u=self.u.copy()
            u[-1,15,col]=v
            with self.assertRaises(ValueError):isolate(u,self.start,7)
        u=self.u.copy()
        u[1,1,2]=.73
        with self.assertRaises(ValueError):isolate(u,self.start,4)

    def test_H2_reject(self):
        for mask in [16,-1]:
            with self.assertRaises(ValueError):isolate(self.u,self.start,mask)
        with self.assertRaises(ValueError):isolate(self.u[:,1:],self.start,7)
        self.u[1,1,0]=float('nan')
        with self.assertRaises(ValueError):isolate(self.u,self.start,7)

    def test_H4_interaction(self):
        # Pair contribution divided equally. Last factor contributes independently.
        v=np.array([[1.+3*(k&1)+2*((k&3)==3)-.5*((k&4)!=0)] for k in range(8)])
        np.testing.assert_allclose(share(v)[:,0],[4.,1.,-.5])
        np.testing.assert_allclose(share(v).sum(0),v[-1]-v[0])
        with self.assertRaises(ValueError):share(v[:7])
        v[2,0]=float('nan')
        with self.assertRaises(ValueError):share(v)

    def test_H5_confirmed(self):
        t=np.arange(10,34,2,dtype='i8')*1_000_000
        x=np.array([.04,-.05,.05,-.06,.07,.08,.04,.1,.1,.1,.1,.1])
        self.assertEqual(crossing(t,x,t[0],t[5]),(6.,10.))
        self.assertIsNone(crossing(t,x,t[0],t[4]))
        self.assertEqual(crossing(t,x,t[0],t[-1],-.015),(14.,18.))
        self.assertEqual(crossing(t,x,t[0],t[-1],+.005),(2.,6.))

    def test_H5_bad_clock(self):
        t=np.array([0,2,4,9],dtype='i8')*1_000_000
        with self.assertRaises(ValueError):crossing(t,np.ones(4),0,t[-1])
        with self.assertRaises(ValueError):crossing(t[::-1],np.ones(4),0,t[-1])

    def test_H7_local(self):
        from s2r_impulse.hold import verify_contacts
        geoms=np.array([11,27,19,35])
        ids=np.array([[0,11],[0,19],[0,27],[0,35]])
        dims=np.array([3,3,1,3])
        self.assertEqual(verify_contacts(ids,dims,geoms,{1}),4)
        for d in [np.ones(4),np.array([3,1,3,3]),np.ones(4)*3]:
            with self.assertRaises(ValueError):verify_contacts(ids,d,geoms,{1})

    def test_H7_unknown(self):
        from s2r_impulse.hold import verify_contacts
        geoms=np.array([11,27,19,35])
        ids=np.array([[0,11],[0,19],[0,27],[0,35]])
        dims=np.array([3,3,1,3])
        with self.assertRaises(ValueError):verify_contacts(ids[:2],dims[:2],geoms,{1})
        with self.assertRaises(ValueError):verify_contacts(ids+1,dims,geoms,{1})
        with self.assertRaises(ValueError):verify_contacts(ids,dims,geoms,{1,4})

    def test_H8_moments(self):
        from s2r_impulse.hold import project
        # Z normal, contact at X=0.02 m and Z=-0.10 m, positive X traction.
        frame=np.eye(3)[[2,0,1]]
        m=project(np.array([0.,1.,0.]),np.array([.02,0.,-.1]),frame,np.array([40.,10.,20.]))
        np.testing.assert_allclose(m,[-.8,-1.])
        with self.assertRaises(ValueError):
            project(np.array([0.,1.,0.]),np.zeros(3),frame,np.array([40.,10.,float('nan')]))
