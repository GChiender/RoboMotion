import unittest
import numpy as np
from s2r_traction.speed_vertical import slope

class Height(unittest.TestCase):
    def test_past(self):
        seed=np.random.default_rng(42)
        t=np.cumsum(seed.integers(1700000,2300000,size=300))+1797000000000000000
        h=.1+.36*(t-t[0])*1e-9
        h[250:]=seed.normal(size=50)
        v=slope(t,h,20)
        np.testing.assert_allclose(v[19:250],.36,atol=1e-12,rtol=0)
        self.assertTrue(np.isnan(v[:19]).all())
