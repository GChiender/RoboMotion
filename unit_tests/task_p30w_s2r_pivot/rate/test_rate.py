import unittest
import numpy as np
from s2r_pivot import rate_fit as rf

class Rate(unittest.TestCase):
    def test_endpoints(self):
        q=np.array([0.,.234,.3,.7,1.1,1.3])
        b=np.c_[q,-q,q]
        res=rf.scale(b,.99)
        np.testing.assert_array_equal(res[:,:2],b[:,:2])
        np.testing.assert_allclose(res[:,2],[0.,.234,.3,.7*.995,1.1*.99,1.3*.99],atol=1e-14)
        np.testing.assert_array_equal(b[:,2],q)

    def test_symmetric_monotonic(self):
        z=np.zeros((5000,3));z[:,2]=np.linspace(0,1.35,len(z))
        for k in rf.RANGE:
            a=rf.scale(z,k)
            np.testing.assert_array_equal(a,-rf.scale(-z,k))
            self.assertTrue((np.diff(a[:,2])>0).all())
            np.testing.assert_array_equal(a[z[:,2]<=.30],z[z[:,2]<=.30])
    def test_input(self):
        for bad in (np.zeros((10,1)),np.array([[0.,0.,np.inf]]),np.array([1])):
            with self.assertRaises(ValueError):rf.scale(bad,1.)
        for k in (1.03,.979,float('nan')):
            with self.assertRaises(ValueError):rf.scale(np.zeros((1,3)),k)
    def test_fit(self):
        a=dict(event='D1L',sim_rate=1.,real_rate=.99)
        b=dict(event='D1R',sim_rate=-1.,real_rate=-1.004)
        self.assertAlmostEqual(rf.coefficient([a,b]),.997)
        for rows in [[a],[a,a],[a,dict(b,event='D2R')],[a,dict(b,real_rate=-1.2)],
                     [a,dict(b,sim_rate=1.)],[a,dict(b,sim_rate=float('nan'))]]:
            with self.assertRaises(ValueError):rf.coefficient(rows)
    def test_windows(self):
        windows=rf.windows(1,4_000_000_001,4_200_000_001)
        self.assertEqual(windows[1],('core',1500000001,2500000001))
        self.assertEqual(windows[-1],('stop',4200000001,4600000001))
        for w in [(0,4000000000,4200000000),(1,100,200),(1,4_000_000_000,3_000_000_000)]:
            with self.assertRaises(ValueError):rf.windows(*w)
    def test_turn(self):
        from s2r_prefix.turns import angles
        phi=np.array([179.,-179.,-177.])*np.pi/360
        q=np.c_[np.zeros((3,2)),np.sin(phi),np.cos(phi)]
        t=np.array([1,2,3])
        np.testing.assert_allclose(angles(t,q,t),[2.,2.])

class Evidence(unittest.TestCase):
    def test_no_cancellation(self):
        from s2r_pivot.rate_review import eval_pair
        z=eval_pair([dict(error_deg=-4.),dict(error_deg=4.)],'error_deg')
        self.assertEqual(z,dict(net=0.,abs_sum=8.,mae=4.))
    def test_real_steady(self):
        from s2r_pivot import rate_review as rev,rate_roll as runner
        d=rev.score(runner.HERE/'正式')
        self.assertFalse(d['device'] or d['adopted'] or d['independent_test'])
        self.assertEqual(d['passed'],0)
        for name in ('full','sr9'):
            v=d['results'][name]
            self.assertTrue(v['steady_improved'])
            self.assertIn('yaw_rmse',v['worse'])
    def test_freeze(self):
        from s2r_pivot import rate_score as sc,rate_roll as runner
        rows,lock=sc.audit(runner.HERE/'正式')
        self.assertEqual([x['event'] for x in lock['observations']],['D1L','D1R'])
        self.assertTrue(.98<lock['gain']<1.)
        self.assertEqual(len(rows),14)
