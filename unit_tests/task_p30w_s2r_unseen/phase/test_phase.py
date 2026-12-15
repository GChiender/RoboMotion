import unittest
import numpy as np
from s2r_unseen.phase_math import evaluate, event, published, partition, drift, predict

class Phase(unittest.TestCase):
    def test_turn(self):
        t=np.arange(50)*20_000_000
        a=2*np.pi*t*2e-9
        leg=np.array([np.cos(a),np.cos(a+np.pi/2)])
        wheel=np.array([np.cos(a),3+2*np.cos(a+np.pi/2)+.5*np.cos(3*a)])
        r=evaluate(t,leg,wheel)
        self.assertAlmostEqual(r['angle'],.25)
        self.assertAlmostEqual(r['mse'],9+2.5+.125)
        self.assertAlmostEqual(r['aligned'],9+.5+.125)
        self.assertAlmostEqual(r['phase'],2.)
        self.assertAlmostEqual(r['amplitude'],.5)
        self.assertAlmostEqual(r['residual'],.125)
        self.assertAlmostEqual(r['opposite'],9+4.5+.125)

    def test_no_reference(self):
        t=np.arange(50)*20_000_000
        x=np.ones((2,50))
        with self.assertRaises(ValueError):
            evaluate(t,x,x)

    def test_skip_gap(self):
        t=np.arange(50)*20_000_000
        x=np.array([np.cos(2*np.pi*t*2e-9)]*2)
        t[25:]+=20_000_000
        with self.assertRaises(ValueError):
            evaluate(t,x,x)

    def test_prior_window(self):
        t=np.arange(115)*20_000_000
        a=2*np.pi*t*2e-9
        x=np.array([np.cos(a),np.cos(a+np.pi/2)])
        x[1,50:]=np.cos(a[50:]-np.pi/2)
        r=event(t,x,x)
        self.assertEqual(len(r),2)
        self.assertIsNone(r[0].get('prior'))
        self.assertAlmostEqual(r[1].get('prior',-1),2.)
        self.assertAlmostEqual(r[1]['aligned'],0.)
        self.assertIsNone(event(t[50:],x[:,50:],x[:,50:])[0].get('prior'))

    def test_mit_limits(self):
        t=np.full(5,10_000_000)
        a=np.array([0,1_000_001,0,-1,10_000_001])
        b=np.array([1_000_000,0,1_000_001,0,10_000_000])
        self.assertEqual(published(t,a,b).tolist(),[True,False,False,False,False])

    def test_signed_components(self):
        # Columns are target and tracking gap. Total error = 2 + (-1) = 1.
        m=np.zeros((50,2))
        r=partition(m,m+[2,-1])
        self.assertAlmostEqual(r['target'],2.)
        self.assertAlmostEqual(r['tracking'],-1.)
        self.assertAlmostEqual(r['target']+r['tracking'],1.)
        a=np.cos(np.arange(50)*2*np.pi/25)
        harmonic=partition(m,np.stack((2*a,-a),axis=1))
        self.assertAlmostEqual(harmonic['target_2hz'],1.)
        self.assertAlmostEqual(harmonic['tracking_2hz'],-.5)

    def test_phase_wrap(self):
        self.assertAlmostEqual(drift([.45,-.45,-.35]),.10)
        self.assertAlmostEqual(drift([-.45,.45,.35]),-.10)
        with self.assertRaises(ValueError):
            drift([.45,-.05])
        with self.assertRaises(ValueError):
            drift([.45])

    def test_only_first_leg_angle(self):
        t=np.arange(150)*20_000_000
        a=2*np.pi*t*2e-9
        b=a+np.repeat([.1,.2,.3],50)*2*np.pi
        x=np.array([np.cos(a),np.cos(b)])
        records=event(t,x,x)
        for r in records[1:]:
            del r['angle']
        self.assertAlmostEqual(predict(records,.1),0.,places=10)
        self.assertGreater(predict(records,0),.1)
