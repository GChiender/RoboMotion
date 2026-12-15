import unittest
import numpy as np
from s2r_recheck import pressure as p
class TestPressure(unittest.TestCase):
    def test_stall(self):
        self.assertTrue(callable(getattr(p,'slow',None)))
        a=np.array([[1,0,-3,0],[0,0,7,2.]])
        v=np.array([[.01,0,.049,0],[0,0,.05,-.1]])
        h=p.slow(a,v)
        self.assertEqual(h['targets'],[1,0,2,1])
        self.assertEqual(h['low'],[1,0,1,0])
        self.assertIsNone(h['fraction'][1])
        with self.assertRaises(ValueError):p.slow(a,v[:1])
