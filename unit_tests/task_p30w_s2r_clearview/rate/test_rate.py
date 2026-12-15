import unittest
import numpy as np
from s2r_clearview import rate


class TestRate(unittest.TestCase):
    def test_drive_only_and_rest(self):
        tau = np.array([60., -60., 0., 31.])
        v = np.array([7.5, -15., 22., 0.])
        np.testing.assert_allclose(rate.limit(tau, v, 1), [30., 0., 0., 31.])
        np.testing.assert_equal(rate.limit(tau, -v, 11), tau)
        np.testing.assert_equal(rate.limit(tau, v, 0), tau)
        np.testing.assert_equal(tau, [60., -60., 0., 31.])

    def test_individual_and_bank(self):
        tau = np.array([20., -10., -1., 3.])
        v = np.array([5., -5., 5., 0.])
        np.testing.assert_allclose(rate.limit(tau, v, 3), [11.25, -10, -1, 3])
        np.testing.assert_allclose(rate.limit(tau, v, 8), [15, -7.5, -1, 3])
        for i in range(1,12):
            u = rate.limit(tau, v, i)
            np.testing.assert_equal(u, -rate.limit(-tau, -v, i))
            self.assertTrue(np.all(abs(u)<=abs(tau)))
            self.assertTrue(np.all(u*tau>=0))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            rate.limit(np.ones(4), np.full(4,np.nan), 2)
        with self.assertRaises(ValueError):
            rate.limit(np.ones(4), np.ones(4), -1)
        with self.assertRaises(ValueError):
            rate.limit(np.ones(3), np.ones(4), 0)


class TestAudit(unittest.TestCase):
    def test_interventions_and_work(self):
        v = np.array([[0.,1.,2.,3.],[-10.,0.,18.,0.]])
        u = np.array([[0.,1.,-2.,3.],[-60.,0.,40.,0.]])
        delivered = np.array([rate.limit(t,w,1) for t,w in zip(u,v)])
        r = rate.stats(v,u,delivered,.0005)
        self.assertEqual(r['steps'],2)
        self.assertEqual(r['edits'],1)
        self.assertEqual(r['affected'],2)
        self.assertEqual(r['first_ms'],.5)
        self.assertEqual(r['envelope_steps'],1)
        self.assertEqual(r['overspeed_steps'],1)
        self.assertAlmostEqual(r['positive_J'],210*.0005)
        self.assertAlmostEqual(r['cut_J'],1120*.0005)

    def test_no_power_transfer_from_braking(self):
        v=np.array([6.,-6.,6.,-6.])
        u=np.array([20.,-20.,-60.,60.])
        y=rate.limit(u,v,11)
        self.assertAlmostEqual(np.maximum(y*v,0).sum(),14.0625)
        np.testing.assert_equal(y[2:],u[2:])

    def test_positivity_and_caps(self):
        gen=np.random.default_rng(52)
        for v,u in zip(gen.uniform(-20,20,(100,4)),gen.uniform(-60,60,(100,4))):
            for i,(mode,cap) in enumerate(rate.GRID):
                y=rate.limit(u,v,i)
                drive=u*v>0
                np.testing.assert_equal(y[~drive],u[~drive])
                if i:
                    self.assertTrue(np.all(abs(y[drive])<=60*np.maximum(0.,1-abs(v[drive])/15)))
                power=np.maximum(v*y,0)
                if mode=='wheel':self.assertLessEqual(max(power),cap+1e-10)
                if mode=='bank':self.assertLessEqual(sum(power),cap+1e-10)

    def test_selection(self):
        from s2r_clearview import rate_run as run
        rows=[dict(series=k,lead=0,trial=i,edits=int(i>3),**dict.fromkeys(run.contact.METRICS,1.))
              for i in range(len(run.GRID)) for k in run.DEV]
        self.assertEqual(run.choose(rows)[0],4)
        rows[-1]['leg']=.8
        self.assertEqual(run.choose(rows)[0],11)
        rows[-1]['series']='D12'
        with self.assertRaisesRegex(ValueError,'development'):run.choose(rows)
        with self.assertRaisesRegex(ValueError,'split'):run.choose(rows[:-1])

    def test_reconstruction_causal_and_effort_capped(self):
        from s2r_clearview.rate_proxy import proxy
        v=np.ones((2,4))
        mt=10+np.arange(4)*2
        u=np.zeros((4,4,6))
        u[:,:,1]=np.arange(4)[:,None]+3
        u[:,:,2]=.5
        u[:,:,4]=2
        u[:,:,5]=7
        jt=np.array([13,14])
        tau,age=proxy(v,jt,u,mt,0)
        np.testing.assert_allclose(tau,np.array([[6.5]*4,[7.]*4]))
        np.testing.assert_equal(age,[1,0])
        tau,age=proxy(v,jt,u,mt,1)
        np.testing.assert_allclose(tau,np.array([[4.5]*4,[6.5]*4]))
        np.testing.assert_equal(age,[3,2])
        with self.assertRaises(ValueError):proxy(v,jt-5,u,mt,0)
