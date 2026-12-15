import unittest
import numpy as np

class Geometry(unittest.TestCase):
    def test_geometry(self):
        from s2r_recheck import grade
        for deg in (1., -1., 2., -2.):
            s=grade.unseen()[0]
            w,xml=grade.ramp(s,deg)
            n,origin=grade.plane(s,deg)
            np.testing.assert_allclose(w.data.geom_xmat[0].reshape(3,3)[:,2], n, atol=1e-12)
            np.testing.assert_allclose(w.data.geom_xpos[0], origin, atol=1e-12)
            np.testing.assert_allclose(w.model.opt.gravity,[0.,0.,-9.81])
            self.assertAlmostEqual((w.data.qpos[:3]-origin)@n,grade.install(s)[0].data.qpos[2])
            self.assertLess(n[0]*deg,0.)

    def test_material(self):
        from s2r_recheck.grade import mu
        self.assertEqual([mu(x) for x in [2.5999,2.6,4.3999,4.4]], [1.,.15,.15,1.])

    def test_effective(self):
        from s2r_recheck import grade
        s=grade.unseen()[0].copy()
        s['start']=[2.6,1.4]
        w,_=grade.ramp(s,1.)
        m=grade.Probe(w,s,1.,True)
        w.actor=grade.ps.PatrolModes(w)
        for i in range(80):
            cmd,hit=m.step(w,[0.,0.,0.])
            self.assertIsNone(hit)
        self.assertEqual(set(m.seen),set(m.ids))
        self.assertEqual(sorted(m.mu[-1]),[.15,.15,1.,1.])
        self.assertTrue(all(x>0 for x in m.load[-1]))

class Coverage(unittest.TestCase):
    def test_loaded(self):
        from s2r_recheck.grade_check import coverage
        drag=np.array([[1.,1.,1.,1.],[.15,1.,.15,1.],[.15,.15,.15,.15]])
        force=np.ones_like(drag)
        ok,num=coverage(drag,force,True)
        self.assertTrue(ok)
        self.assertEqual(num,1)
        force[1]=0
        self.assertFalse(coverage(drag,force,True)[0])
        force[1]=1.
        force[:,0]=0.
        self.assertFalse(coverage(drag,force,True)[0])

    def test_bad_friction(self):
        from s2r_recheck.grade_check import contact_values
        x=np.array([[2.59,2.60,4.40,4.39]])
        actual=np.array([[1.,.15,0.,.15]])
        contact_values(x,actual,True)
        actual[0,0]=.15
        with self.assertRaises(ValueError):contact_values(x,actual,True)

class Warm(unittest.TestCase):
    def test_no_reset(self):
        from s2r_recheck import grade,grade_wait
        s=grade.unseen()[0]
        w,_=grade.ramp(s,-1)
        probe=grade.Probe(w,s,-1,False)
        actor,initial=grade_wait.prepare(w,probe)
        self.assertIs(actor,w.actor)
        self.assertEqual(len(initial),80)
        self.assertEqual(w.steps,80)
        self.assertAlmostEqual(w.data.time,1.6)
        self.assertGreater(max(x[-2] for x in initial[-25:]),.01)
        self.assertIsNotNone(w.previous)

class Outcome(unittest.TestCase):
    def test_late(self):
        from s2r_recheck.grade_report import flags
        self.assertEqual(flags('measured',2200),[])
        self.assertEqual(flags('measured',2201),['late_stop'])
        self.assertEqual(flags('arrival_unconfirmed',3200),['late_stop','arrival_unconfirmed'])
        self.assertEqual(flags('cold_start',None),['cold_start'])
