import numpy as np,unittest,math
from s2r_rgb import audit
class Audit(unittest.TestCase):
    def test_recompute(self):
        self.assertTrue(callable(audit.errors))
        p=np.zeros((26,45));p[:,:2]=[.03,.04]
        p[:,3]=1;p[0,7]=1;p[1,7]=.003;p[2,12]=-.01
        np.testing.assert_allclose(audit.errors(p,520,[0,0],math.radians(358)),[.05,2,.003,.01])
        with self.assertRaises(ValueError):audit.errors(p,499,[0,0],0)
        with self.assertRaises(ValueError):audit.errors(p,540,[0,0],0)
