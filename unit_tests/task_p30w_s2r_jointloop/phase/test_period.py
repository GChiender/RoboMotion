import unittest
import numpy as np
from s2r_jointloop.phase_period import decomposition,phasor,paired,wrap,windows,resize
from s2r_jointloop.phase import MS

class Spectra(unittest.TestCase):
    def test_exact(self):
        rng=np.random.default_rng(5)
        for n in (99,100):
            a,b=rng.normal(size=(2,n,4))
            v=decomposition(a,b)
            np.testing.assert_allclose(v['bias2']+v['spectrum2']+v['phase2'],np.mean((a-b)**2,0),atol=1e-12)
            np.testing.assert_allclose(v['bias2']+v['scale2']+v['shape2'],np.mean((a-b)**2,0),atol=1e-12)
    def test_phase(self):
        t=np.arange(400)*.02
        a=np.sin(4*np.pi*t[:,None])
        b=np.cos(4*np.pi*t[:,None])
        p=decomposition(a,b)
        self.assertAlmostEqual(p['phase2'][0],1.)
        self.assertAlmostEqual(p['spectrum2'][0],0.)
        np.testing.assert_allclose(decomposition(a,2*a+3)['phase2'],0.,rtol=0,atol=1e-10)
        p=paired(phasor(t,a,2.),phasor(t,b,2.))
        self.assertAlmostEqual(p[0]['start_deg'],90.,places=5)
        self.assertAlmostEqual(p[0]['drift_deg'],0.,places=5)
        self.assertIsNone(paired(phasor(t,a,2.),phasor(t,b*0+2,2.))[0]['drift_deg'])
    def test_partition(self):
        t=np.arange(1120)*20*MS
        e=np.array([[100,10100],[11200,21100]])*MS
        z=windows(t,e)
        for k in ('L','R'):
            a=z[k+'_early'].astype(int)+z[k+'_mid']+z[k+'_late']
            np.testing.assert_array_equal(a,z[k+'_center'])
    def test_resized(self):
        t=np.arange(200)*20*MS
        v=np.zeros((len(t),3));v[5:60,2]=1;v[110:150,2]=-1
        z={'cmd_board_ns':t,'cmd':v}
        y=resize(z,t[60],t[110],20*MS)
        np.testing.assert_array_equal(y['cmd'][111:],v[110:])
        np.testing.assert_array_equal(y['cmd'][:60],v[:60])
        self.assertFalse(y['cmd'][60:111].any())
        self.assertTrue(np.all(np.diff(y['cmd_board_ns'])>0))
        np.testing.assert_array_equal(y['cmd_board_ns'][111:],t[110:]+20*MS)
        with self.assertRaises(ValueError):resize(z,t[60],t[110],10*MS)
