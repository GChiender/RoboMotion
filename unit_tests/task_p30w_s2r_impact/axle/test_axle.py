import unittest
import numpy as np
from s2r_impact import axle_core as c

class Copy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.eng=c.rr.p.s.world()
        cls.origin=cls.eng.world.model
    def test_symmetric(self):
        eng=self.eng
        depth=c.change(eng,self.origin,'a79')
        m=eng.world.model
        self.assertEqual(depth,.006)
        ids=[0,*[m.geom(k+'_foot_0').id for k in ['FL','FR','RL','RR']]]
        np.testing.assert_array_equal(m.geom_solref[ids,0],np.full(5,.01))
        np.testing.assert_array_equal(m.geom_solimp[ids,:3],np.tile([.30,.80,.012],(5,1)))
        np.testing.assert_array_equal(m.dof_armature[eng.world.vi[-4:]],np.full(4,.0135))
        np.testing.assert_array_equal(m.dof_frictionloss[eng.world.vi[-4:]],np.full(4,.5))
        self.assertTrue((self.origin.geom_solref[:,0]==.005).all())
        np.testing.assert_array_equal(m.geom_size,self.origin.geom_size)
        np.testing.assert_array_equal(m.body_inertia,self.origin.body_inertia)
    def test_unknown(self):
        with self.assertRaises(ValueError):c.change(self.eng,self.origin,'posthoc')
    def test_modes(self):
        self.assertEqual(len(set(c.GRID.values())),81)
        self.assertEqual(c.GRID['m57'],(.005,(.90,.95,.001),.003,(.018,1.5)))

class Ranking(unittest.TestCase):
    def setUp(self):
        from s2r_impact import axle_rank as r
        self.r=r
        self.keys=r.q.TRAIN
        self.rows=[dict(case=k,mode=m,clipped=0,closure=.0005,**dict.fromkeys(r.FIELDS,1.)) for k in self.keys for m in ['base',*r.GRID]]
        for row in self.rows:
            if row['mode']=='a01':row['RL']=.4
    def runit(self):
        return self.r.choose(self.rows,self.keys)[0]
    def test_improved(self):
        self.assertEqual(self.runit(),'a01')
    def test_unseen(self):
        self.rows[2]['case']='D2L'
        with self.assertRaises(ValueError):self.runit()
    def test_duplicate(self):
        self.rows.extend(self.rows[:1])
        with self.assertRaises(ValueError):self.runit()
    def test_nan(self):
        self.rows[2]['RL']=np.nan
        with self.assertRaises(ValueError):self.runit()
    def test_saturation(self):
        self.rows[2]['clipped']=1
        self.assertEqual(self.runit(),'m57')
    def test_highest(self):
        self.rows[2]['mit']=1.16
        self.assertEqual(self.runit(),'m57')
    def test_average(self):
        self.rows[2]['RR']=1.21
        self.assertEqual(self.runit(),'m57')
    def test_minimax(self):
        self.rows[2]['RL']=1.32
        for row in self.rows:
            if row['mode']=='a02':row['RL']=.95
        self.assertEqual(self.runit(),'a02')

class Effort(unittest.TestCase):
    def get(self,z,t=None,sim=5):
        from s2r_impact.axle_edge import interval
        t=np.array(t if t is not None else [1,3,5,7,9,11,13],float)
        return interval(t,t*0,t*0+10,np.array(z),2.,sim)
    def test_time(self):
        r=self.get([0,0,0,10,10,10,10])
        self.assertEqual(r['status'],'within')
        self.assertEqual((r['left_ms'],r['right_ms']),(5,7))
    def test_limit(self):
        self.assertEqual(self.get([0,0,0,10,10,10,10],sim=3)['status'],'within')
        self.assertEqual(self.get([0,0,0,10,10,10,10],sim=2.9)['status'],'uncertain')
        self.assertEqual(self.get([0,0,0,0,0,10,10],sim=4)['status'],'outside')
    def test_short(self):
        self.assertEqual(self.get([0,10,10,10,10,10,10])['status'],'unknown')
    def test_reversion(self):
        self.assertEqual(self.get([0,0,10,10,0,10,10])['status'],'unknown')
    def test_unclear(self):
        self.assertEqual(self.get([0,0,4,4,4,10,10])['status'],'unknown')
    def test_gap(self):
        with self.assertRaises(ValueError):self.get([0,0,10,10,10,10,10],[1,3,8,9,10,11,12])

class Pair(unittest.TestCase):
    def test_wheel(self):
        from s2r_impact.axle_pair import pair
        w=c.rr.p.s.world().world
        m=w.model
        d=c.rr.mj.MjData(m)
        d.qvel[w.vi[14]]=5.
        names=list(c.rr.b.prior.Driver('zero').walk.names)
        c.rr.mj.mj_forward(m,d)
        x=pair(w,d,names,0)
        self.assertAlmostEqual(abs(x[3]),.54,places=3)
        self.assertAlmostEqual(x[0],x[3])
        d.qvel[:3]=[2.,-3.,1.]
        d.qpos[:3]=[4.,1.,1.]
        c.rr.mj.mj_forward(m,d)
        np.testing.assert_allclose(pair(w,d,names,0),x,atol=1.e-9)
    def test_nonsense(self):
        from s2r_impact.axle_pair import pair
        with self.assertRaises(ValueError):pair(None,None,None,2)
