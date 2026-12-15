from s2r_detour import view
import unittest,base64
import numpy as np


class View(unittest.TestCase):
    def test_runs(self):
        self.assertEqual(view.spans([True,True,False,True]),[[0,2],[3,4]])
    def test_codec(self):
        vals=np.array([2.,1.99964,1.99982,-1.3,4.,4.00001])
        b,over=view.encode(vals,1e5)
        d=np.frombuffer(base64.b64decode(b),dtype=np.int8).astype(int)
        for i,j in over:d[i]=j
        np.testing.assert_allclose(np.cumsum(d)/1e5,vals,atol=1e-8)
    def test_short(self):
        with self.assertRaises(ValueError):view.body(np.zeros((28000,7)),{})
