import unittest
import numpy as np
from s2r_continuum import brake as b

class Budget(unittest.TestCase):
    def test_inherited(self):
        t=np.array([101,1000000101],dtype='int64')
        real=np.array([[2,0,0,0,0]]*2,float)
        sim=real.copy()
        sim[:,1]=2.
        x=b.budget(t,real,sim)
        self.assertAlmostEqual(x['entry'],180/np.pi)
    def test_cross_terms(self):
        t=np.array([0,250000000,1000000000])
        real=np.array([[1,3,0,1,1]]*3,float)
        sim=np.array([[2,4,1,2,0],[2,6,1,2,0],[2,6,1,2,0]],float)
        x=b.budget(t,real,sim)
        self.assertAlmostEqual(np.radians(x['total']),.375)
        self.assertAlmostEqual(np.radians(x['entry']),.75)
        self.assertAlmostEqual(np.radians(x['net']),.75*1.75)
        self.assertAlmostEqual(np.radians(x['wheel']),.75)
        y=b.budget(t,sim,real)
        for k,v in y.items():self.assertAlmostEqual(v,-x[k])

    def test_clocks(self):
        for t in [[1],[1,0],[1,1],[1.,2.]]:
            with self.assertRaises(ValueError):b.quadrature(np.array(t))

    def test_inertia(self):
        t=np.array([0,5])
        real=np.ones((2,5))
        for v in [0,-1,np.inf,np.nan]:
            sim=real.copy()
            sim[1,0]=v
            with self.assertRaises(ValueError):b.budget(t,real,sim)

class Correction(unittest.TestCase):
    def test_restore(self):
        # Vertical in the body frame, inertia 5, COM to the left of the base.
        vertical=np.array([0.,.6,.8])
        angular=np.r_[np.zeros(3),[0.,3.,4.],.1]
        jac=np.eye(3,7)
        jac[0,3:6]=vertical
        delta=b.kick(vertical,angular,jac,2.5)
        np.testing.assert_allclose(delta,[-.5,0,0,0,.3,.4,0],atol=1.e-12)
        self.assertAlmostEqual(angular@delta,2.5)
        np.testing.assert_allclose(jac@delta,0.,atol=1.e-12)
    def test_bad_basis(self):
        u=np.array([0,0,1])
        a=np.r_[np.zeros(5),1]
        j=np.eye(3,6)
        for g,h,x,q in [(u*2,a,j,1),(u,a*0,j,1),(u,a,j*0,1),(u,a,j,float('inf'))]:
            with self.assertRaises(ValueError):b.kick(g,h,x,q)

    def test_opposite(self):
        a=np.r_[np.zeros(5),2]
        j=np.eye(3,6)
        u=np.array([0,0,1])
        np.testing.assert_allclose(b.kick(u,a,j,2),-b.kick(u,a,j,-2))

class Stamp(unittest.TestCase):
    def test_previous(self):
        # Simulated step exactly at hold cannot use the sample published then.
        grid=np.arange(5,dtype=np.int64)*500000+1000000000000000000
        imu=grid[[0,2,4]]
        joint=grid[[0,1,3,4]]
        self.assertEqual(b.before(grid,imu,joint,grid[-1]),(3,1,1))
    def test_gap(self):
        grid=np.arange(0,30_000_000,500_000)
        for i,j in [(grid[:2],grid),(grid,grid[:20]),(grid[::-1],grid)]:
            with self.assertRaises(ValueError):b.before(grid,i,j,grid[-1])

    def test_no_prefix(self):
        g=np.arange(10)
        with self.assertRaises(ValueError):b.before(g,g,g,g[0])

class Sampling(unittest.TestCase):
    def test_alignment(self):
        from s2r_continuum.brake_plant import at_joint
        t0=1_790_000_000_000_000_000
        jt=t0+np.array([0,80,130],dtype=np.int64)
        t=t0+np.array([20,80,110])
        j=np.array([0,8,3])[:,None,None]
        for kind,want in [('last',[0,8,8]),('next',[8,8,3]),('interp',[2,8,5])]:
            np.testing.assert_allclose(at_joint(t,jt,j,kind).ravel(),want)
        with self.assertRaises(ValueError):at_joint(t+140,jt,j,'interp')
        with self.assertRaises(ValueError):at_joint(t,jt,j,'other')

    def test_components(self):
        from s2r_continuum.brake_plant import matrix
        from types import SimpleNamespace
        import mujoco as mj
        # A 2 kg sphere at root; 16 centered 1 kg spheres with z hinges at the same point.
        parts=''.join('<body><joint type="hinge" axis="0 0 1"/><geom type="sphere" size="1" mass="1"/></body>' for i in range(16))
        model=mj.MjModel.from_xml_string('<mujoco><worldbody><body name="base_link"><freejoint/>' +
                          '<geom type="sphere" size="1" mass="2"/>'+parts+'</body></worldbody></mujoco>')
        w=SimpleNamespace(model=model,qi=np.arange(7,23),vi=np.arange(6,22))
        x=matrix(w,np.array([[0.,0.,0.,1.]]),np.array([[0.,0.,2.]]),np.zeros((1,16)),np.ones((1,16)))
        np.testing.assert_allclose(x,[[7.2,20.8,0.,4.8,1.6]],atol=1.e-9)
