import unittest
import numpy as np
from s2r_pivot import grip_math as g
class Inverse(unittest.TestCase):
    def test_rotation(self):
        arm=np.array([[[.4,.2],[-.4,.2],[.4,-.2],[-.4,-.2]]])
        b=(arm*1.7+[.31,-.14])[...,None]
        np.testing.assert_allclose(g.solve(arm,b,np.ones((1,4))),[[1.7]])

    def test_without_support(self):
        arm=np.array([[[.4,.2],[-.4,.2],[.4,-.2],[-.4,-.2]]])
        b=(arm*1.7+[.31,-.14])[...,None]
        for weight in ([0,0,0,0],[0,0,.5,0]):
            self.assertTrue(np.isnan(g.solve(arm,b,np.array([weight]))).all())
        self.assertTrue(np.isnan(g.solve(arm*0,b,np.ones((1,4)))).all())
        with self.assertRaises(ValueError):g.solve(arm,b,-np.ones((1,4)))

    def test_weighted(self):
        arm=np.array([[[.4,.2],[-.4,.2],[.4,-.2],[-.4,-.2]]])
        b=(arm*(-1.5)+[.31,-.14])[...,None]
        b[0,0]+=17.
        np.testing.assert_allclose(g.solve(arm,b,np.array([[0,3,0,5]])),[[-1.5]])

    def test_additive(self):
        rng=np.random.default_rng(3506)
        J=rng.standard_normal((2,4,2,22))
        v=rng.standard_normal((2,22))
        ids=np.arange(6,22)
        q=np.array([[0.,0.,0.,1.],[0.,0.,0.,1.]])
        a,res=g.decompose(J,v,ids,q,np.ones((2,4)))
        tot=[]
        for i in range(2):
            design=np.column_stack((np.tile(np.eye(2),(4,1)),J[i,:,:,5].reshape(-1)))
            x=v[i].copy();x[[0,1,2,5]]=0
            rhs=-np.einsum('ijk,k->ij',J[i],x).reshape(-1)
            beta=np.linalg.lstsq(design,rhs,rcond=None)[0]
            tot.append(beta[-1])
            self.assertAlmostEqual(res[i],np.linalg.norm(rhs-design@beta)/2)
        np.testing.assert_allclose(a.sum(1),tot,atol=1e-12)
        v[:,5]+=1000.
        changed,_=g.decompose(J,v,ids,q,np.ones((2,4)))
        np.testing.assert_array_equal(changed,a)

    def test_time(self):
        it=np.arange(4)*5000000
        t=np.array([1000000,3000000,5000000,7000000])
        values=np.zeros((4,10));values[:,9]=[1,-1,1,-1];values[:,4]=np.arange(4)
        gyro,q=g.imugrid(t,it,values)
        np.testing.assert_allclose(gyro[:,1],[.2,.6,1.,1.4])
        np.testing.assert_allclose(abs(q[:,3]),np.ones(4))
        for bad in (t[::-1],t+23000000,t[::3]):
            with self.assertRaises(ValueError):g.imugrid(bad,it,values)
        with self.assertRaises(ValueError):g.heading(q*0)

    def test_intervals(self):
        t=np.arange(5)*5000000
        degrees,coverage=g.integrate(t,np.radians([0.,10.,20.,30.,40.]),[2500000,17500000])
        self.assertAlmostEqual(degrees,.30)
        self.assertEqual(coverage,15.)
        rates=np.radians([0.,10.,np.nan,30.,40.])
        self.assertEqual(g.integrate(t,rates,[2500000,17500000])[1],5.)
        self.assertEqual(g.integrate(t,rates,[5000000,15000000]),(None,0.))
        with self.assertRaises(ValueError):g.integrate(t,rates,[-1,3])

class Geometry(unittest.TestCase):
    def test_urdf_finite_difference(self):
        from s2r_pivot.grip_stream import chain,base,verify_model,points,jac,mj,HERE
        from unittest.mock import patch
        raw,args,_,_=chain.setup()
        with patch.object(base.phase,'WORK',HERE),patch.object(base.policy_clock,'WORK',HERE):
            run=base.phase.independent(args['cmd'],args['t'],base.old.LAG,args['params'])
        w=run.world
        m,d=w.model,w.data
        ids=verify_model(m,args['names'])
        mj.mj_fwdPosition(m,d)
        ctr,x=points(m,d,ids)
        rng=np.random.default_rng(54)
        qdot=rng.normal(0,.2,m.nv)
        expected=jac(m,d,ids,x)@qdot
        b=m.geom_bodyid[ids]
        fixed=np.einsum('nij,ni->nj',d.xmat[b].reshape(4,3,3),x-d.xpos[b])
        def moved(dt):
            s=mj.MjData(m)
            s.qpos[:]=d.qpos
            mj.mj_integratePos(m,s.qpos,qdot,dt)
            mj.mj_fwdPosition(m,s)
            return s.xpos[b]+np.einsum('nij,nj->ni',s.xmat[b].reshape(4,3,3),fixed)
        np.testing.assert_allclose((moved(1.e-6)-moved(-1.e-6))/2.e-6,expected,atol=1e-8)

class Addends(unittest.TestCase):
    def test_single(self):
        ids=np.arange(6,22)
        j=np.zeros((1,4,2,22))
        j[0,:,:,5]=[[1.,1.],[1.,-1.],[-1.,1.],[-1.,-1.]]
        j[0,2,:,9]=[-1.,0.]
        v=np.zeros((1,22));v[0,9]=8
        out=g.by_axis(j,v,ids,np.array([[0.,0.,0.,1.]]))
        expected=np.zeros((1,16));expected[0,3]=-1.
        np.testing.assert_allclose(out,expected)
