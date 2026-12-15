import unittest
import numpy as np
from s2r_jointloop.phase_seed import initialize,advance

class Seed(unittest.TestCase):
    def test_delay(self):
        t=np.arange(.8,2.,.02)
        cfg={'hz':2.,'coef':np.zeros((5,16))}
        cfg['coef'][1]=2.;cfg['coef'][2]=-.4
        actual=advance(cfg,t,.75)
        delta=initialize(cfg,t,actual[:,3::4])
        self.assertAlmostEqual(delta,.75,places=4)
        with self.assertRaises(ValueError):initialize(cfg,np.r_[t,2.0],np.vstack([actual[:,3::4],np.zeros(4)]))
    def test_zero(self):
        t=np.arange(.8,2.,.02)
        cfg={'hz':2.,'coef':np.zeros((5,16))}
        with self.assertRaises(ValueError):initialize(cfg,t,np.ones((len(t),4)))
