import unittest
import numpy as np
from s2r_jointloop.phase_predict import triggers,template,forecast
from s2r_jointloop.phase import MS

class Predict(unittest.TestCase):
    def test_prefix(self):
        t=np.arange(0,5000,20)*MS
        tc=np.arange(-20,5100,20)*MS
        u=np.zeros((len(tc),3))
        u[(tc>=100*MS)&(tc<2050*MS),2]=1.
        u[(tc>=2900*MS)&(tc<4900*MS),2]=-.18
        key,elapsed=triggers(t,tc,u)
        self.assertEqual(key[5],'')
        self.assertEqual(key[6],'fast_L')
        self.assertEqual(key[149],'slow_R')
        self.assertEqual(key[120],'')
        self.assertAlmostEqual(elapsed[6],.02)
        origin=np.zeros((len(t),16))
        q={'hz':2.,'coef':np.ones((5,16)).tolist()}
        bank={'slow_R':q,'fast_L':q}
        expected=forecast(bank,t,tc,u,origin)
        for i in (15,75,104,204):
            prior=tc<=t[i-1]
            actual=forecast(bank,t[:i],tc[prior],u[prior],origin[:i])
            for n in expected:np.testing.assert_allclose(expected[n][:i],actual[n],atol=1e-12,rtol=0)
    def test_template(self):
        t=np.arange(400)*.02
        x=np.cos(2*np.pi*2.0*t[:,None]+np.arange(16))+np.arange(16)
        bank=template(t,x)
        self.assertAlmostEqual(bank['hz'],2,places=2)
        np.testing.assert_allclose(bank['coef'][0],np.arange(16),atol=.001)
