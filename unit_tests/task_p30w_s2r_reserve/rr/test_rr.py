import unittest
import numpy as np
from s2r_reserve import rr_core as c

class Physics(unittest.TestCase):
    def test_four_common_wheels(self):
        self.assertEqual(len(c.modes()),60)
        self.assertEqual(c.modes()['base'],(0.,0.,1.,100))
    def test_contact_roll(self):
        # v = v_center + omega x radius = 0 on the floor
        v=c.slip([0,1,0],[.5,0,0],[0,5,0],[0,0,-.10])
        np.testing.assert_allclose(v,[0,0],atol=1.e-12)
    def test_contact_skid(self):
        v=c.slip([0,1,0],[.7,.1,.3],[0,5,0],[0,0,-.10])
        np.testing.assert_allclose(v,[.2,.1],atol=1.e-12)
    def test_invalid_plane(self):
        with self.assertRaises(ValueError):c.slip([0,0,1],[0,0,0],[0,5,0],[0,0,-.1])
    def test_airborne(self):
        a=np.zeros((2,3));a[:,1]=4.
        self.assertIsNone(c.weighted(a[:,1],a[:,0]))
    def test_weighted(self):
        self.assertAlmostEqual(c.weighted(np.array([1.,-3.,1.]),np.array([1.,3.,0.])),np.sqrt(7))
    def test_phase(self):
        stamps=np.array([250_000,1_500_000])
        prefix_t=np.array([-3_000_000,-1_000_000])
        prefix_x=np.array([[-3.],[-1.]])
        x=np.arange(401)[:,None]*.5
        np.testing.assert_allclose(c.sense(stamps,1,x,prefix_t,prefix_x)[:,0],[-.25,1.])
    def test_future(self):
        with self.assertRaises(ValueError):
            c.sense(np.array([1_000_000]),1,np.zeros((401,1)),np.array([1]),np.zeros((1,1)))

class Fit(unittest.TestCase):
    def setUp(self):
        from s2r_reserve import rr_fit as f
        self.f=f
        self.rows=[dict(case=k,mode=m,wheel=1.,rr=1.,leg=1.,gyro=1.,mit=1.,clipped=0,closure=.001)
                   for k in f.q.TRAIN for m in f.GRID]
        self.winner=self.rows[1]
        self.winner.update(wheel=.1,rr=.1)
    def test_review_excluded(self):
        self.rows[-1]['case']='D2L'
        with self.assertRaises(ValueError):self.f.rank(self.rows)
    def test_duplicate(self):
        with self.assertRaises(ValueError):self.f.rank(self.rows+self.rows[:1])
    def test_tradeoff(self):
        self.assertEqual(self.f.rank(self.rows)[0],['m01','m01'])
        self.winner['gyro']=1.11
        self.assertEqual(self.f.rank(self.rows)[0],['base','m01'])
    def test_clip(self):
        self.winner['clipped']=1
        self.assertNotEqual(self.f.rank(self.rows)[0][1],'m01')

class Rim(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from s2r_reserve import rr_roll as r,rr_rim
        cls.r=r
        cls.rim=rr_rim
        cls.w=r.p.s.world().world
        cls.names=list(r.b.prior.Driver('zero').walk.names)
    def test_unobserved_translation(self):
        m=self.w.model
        d=self.r.mj.MjData(m)
        d.qvel[self.w.vi[-1]]=5
        d.qpos[self.w.qi[11]]=.6
        self.r.mj.mj_forward(m,d)
        x,y=self.rim.kin(self.w,d,self.names)
        self.assertGreater(np.ptp(x),.01)
        self.assertAlmostEqual(np.linalg.norm(np.subtract(y[-1],y[-2])),.54,places=3)
        d.qvel[:3]=[.5,.9,.2]
        d.qpos[:3]=[1,.4,.8]
        self.r.mj.mj_forward(m,d)
        a,b=self.rim.kin(self.w,d,self.names)
        np.testing.assert_allclose(x,a,atol=1e-9)
        np.testing.assert_allclose(np.subtract(b[-1],b[-2]),np.subtract(y[-1],y[-2]),atol=1e-9)
    def test_physics_visible(self):
        from types import SimpleNamespace
        w=SimpleNamespace(model=self.w.model,vi=self.w.vi)
        self.r.change(SimpleNamespace(world=w),w.model,'m57')
        self.assertEqual(w.model.opt.impratio,3.)
        self.assertEqual(self.w.model.opt.impratio,100.)
        v=w.vi[-4:]
        for k,z in [('dof_damping',1.),('dof_armature',.018),('dof_frictionloss',1.5)]:
            np.testing.assert_array_equal(getattr(w.model,k)[v],np.full(4,z))
        np.testing.assert_array_equal(self.w.model.geom_size,w.model.geom_size)
        np.testing.assert_array_equal(self.w.model.body_inertia,w.model.body_inertia)
