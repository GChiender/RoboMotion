import unittest
from s2r.native import world
import numpy as np
class WorldTest(unittest.TestCase):
    def test_restart(self):
        w=world()
        self.assertTrue(callable(getattr(w.actor,'reset',None)))
        w.reset()
        w.step([0,0,0])
        first=w.data.qpos.copy()
        w.step([0,0,.7])
        w.reset()
        w.step([0,0,0])
        np.testing.assert_allclose(w.data.qpos,first,atol=1e-10)
if __name__=="__main__":unittest.main()
