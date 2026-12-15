from s2r_contactfit import vault_time as t
import unittest,numpy as np
class Clock(unittest.TestCase):
    def test_causal(self):
        self.assertEqual(t.causal([10,20,30],[1,3,4],[9,19,29],[1,4,5],20).tolist(),[0,0,1])
    def test_clock(self):
        self.assertEqual(t.causal([10,20,30],[2,3,4],[8,11],[1,2],9).tolist(),[0,1,-1])
    def test_missing(self):
        self.assertEqual(t.causal([9],[9],[10],[9],3).tolist(),[-1])
    def test_reversed(self):
        with self.assertRaises(ValueError):t.causal([3],[2],[5,1],[1,2],1)
    def test_repeated(self):
        with self.assertRaises(ValueError):t.causal([3],[2],[1,1],[1,2],1)
    def test_shape(self):
        self.assertFalse(t.array_equal(['{1,2}','{3}'],np.array([[1.,2.],[3.,4.]])))
    def test_missing_values(self):
        self.assertTrue(t.array_equal(['{1,2}',r'\N'],np.array([[1.,2.],[np.nan,np.nan]])))
    def test_mismatch(self):
        self.assertFalse(t.array_equal(['{1,3}'],np.array([[1.,2.]])))
    def test_exact(self):
        self.assertTrue(t.array_equal(['{{1,3},{4,5}}'],np.array([[[1.,3.],[4.,5.]]])))
