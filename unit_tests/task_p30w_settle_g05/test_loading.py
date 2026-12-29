import unittest
import numpy as np
from core_v01.controller import Q_STAND,targets, REF
from firm_landing import jacobian as reference
from share_probe import jac, taper, reduce, per_wheel, simulate

class Loading(unittest.TestCase):
    def test_passive_shares_and_early_and_total_peaks(self):
        g=np.array([0.,0.,-1.])
        q=Q_STAND.copy()
        u=targets(q,0.)
        f=np.zeros(16)
        self.assertAlmostEqual(jac(2,q,g),reference(q,g))
        for k in range(4):
            self.assertAlmostEqual(jac(k,q,g),reference(q,g))
            self.assertEqual(reduce(k,u,q,f,g,'load',2),0.)
        u[9,0]+=.15
        self.assertGreater(reduce(1,u,q,f,g,'load',2),0.)
        self.assertTrue(0<taper(.9)<1)
        self.assertEqual(taper(0.),0)
        self.assertEqual(taper(.5),1)
        a=np.zeros((2500,4));a[180:220,0]=100.;a[-1,1]=220.
        r=per_wheel(a,4)
        self.assertAlmostEqual(r['early_FL_20n'],100.)
        self.assertAlmostEqual(r['early_FL_ns'],2.)
        self.assertEqual(r['early_FR_n'],0)
        self.assertEqual(r['whole_FR_n'],220.)

    def test_untouched_force_signals(self):
        a=simulate(('firm',('step',.9,-1.3,150,2,1,150)))
        self.assertEqual(a['status'],'ok')
        self.assertAlmostEqual(a['early_RL_20n'],289.457,places=2)
        self.assertAlmostEqual(a['early_FR_20n'],455.127,places=2)
        self.assertAlmostEqual(a['whole_RL_n'],1037.009,places=2)

class PairedLegs(unittest.TestCase):
    def test_jacobian_and_symmetric_extension(self):
        from pair_support import length, shorten
        from share_probe import jac
        q=Q_STAND.copy()
        q[5]+=.08
        v=np.zeros(16);v[5]=-.5;v[9]=1.
        d=1e-6
        j=(length(q+v*d)-length(q-v*d))/(2*d)
        self.assertAlmostEqual(j[1],jac(1,q,[0,0,-1.]))
        u=targets(q,0.)
        before=length(u[:,0])
        shorten(u,1,.004,'aligned')
        after=length(u[:,0])
        self.assertLess(abs(after[1]-before[1]+.004),1e-4)
        np.testing.assert_equal(before[[0,2,3]],after[[0,2,3]])
        copy=u.copy()
        shorten(u,1,-.01,'aligned')
        np.testing.assert_equal(copy,u)

class Reach(unittest.TestCase):
    def test_inverse_keeps_longitudinal_axis(self):
        from reach_transfer import adjust
        from pair_support import length
        q=Q_STAND.copy()
        q[4:8]+=[-.1,.2,.03,-.04]
        x=lambda q: .32*(np.sin(q[4:8])+np.sin(q[4:8]+q[8:12]))
        target=np.array([.462,.476,.472,.469])
        result=adjust(q,target)
        np.testing.assert_allclose(x(q),x(result),atol=1.e-12,rtol=0)
        np.testing.assert_allclose(length(result),target,atol=1.e-12,rtol=0)
        np.testing.assert_array_equal(q[:4],result[:4])
        np.testing.assert_array_equal(q[12:],result[12:])
        for v in (np.ones(4),target*np.nan,target[:3]):
            with self.assertRaises(ValueError):adjust(q,v)
