import unittest
import numpy as np
from s2r_jointloop.phase_validate import single,orthogonal

class Audit(unittest.TestCase):
    def test_phase(self):
        t=np.arange(60)*.02+.8
        model={'hz':2.,'coef':np.zeros((5,16))}
        model['coef'][2]=1.
        self.assertAlmostEqual(single(model,t,np.cos(t*4*np.pi-.3),3),-.3,places=6)
        with self.assertRaises(ValueError):single(model,t,np.zeros(len(t)),3)
    def test_orthogonal(self):
        a=np.random.default_rng(72).normal(size=(225,16))
        b=2*a+1
        self.assertLess(np.max(abs(orthogonal(a,b)[2])),1e-10)
