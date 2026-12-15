import unittest
import numpy as np
from s2r_support.contact import ranges

class Support(unittest.TestCase):
    def test_whole_runs_only(self):
        self.assertEqual(ranges(np.array([1,1,0,1,0,1,1,1],bool),2),[(0,2),(5,8)])

    def test_invalid_timing(self):
        with self.assertRaises(ValueError):
            ranges(np.array([1,2,3]),0)

    def test_empty(self):
        self.assertEqual(ranges(np.zeros(4,bool),1),[])

    def test_zero_load_is_not_zero_velocity(self):
        from s2r_support.contact import slip
        self.assertIsNone(slip(np.zeros(4),np.zeros(4)))

    def test_weighted(self):
        from s2r_support.contact import slip
        self.assertAlmostEqual(slip(np.array([100.,300.]),np.array([100.,1200.])),np.sqrt(3.25))

    def test_invalid_load(self):
        from s2r_support.contact import slip
        with self.assertRaises(ValueError):
            slip(np.array([100.,-1.]),np.ones(2))

    def test_split_moment(self):
        from s2r_support.contact import torques
        p=np.array([[2.,1.,0.],[0.,1.,0.]])
        f=np.array([[1.,-2.,10.],[1.,2.,11.]])
        c=np.array([1.,0.,1.])
        normal,horizontal=torques(p,f,c)
        np.testing.assert_array_equal(normal,[21.,1.,0.])
        np.testing.assert_array_equal(horizontal,[0.,-2.,-6.])
        np.testing.assert_array_equal(torques(p+42,f,c+42),[normal,horizontal])

    def test_terminal_half_step(self):
        from s2r_support.contact import span_end
        grid=np.arange(8000,dtype=np.int64)*500000
        self.assertEqual(span_end(grid),4_000_000_000)

    def test_support_crosses_impact(self):
        from s2r_support.contact import early
        ev={'stop_ms':2741.,'confirmation_ms':2486.5}
        self.assertTrue(early(ev,2603.5))
        self.assertFalse(early(ev,2486.5))
        self.assertTrue(early(ev,None))

    def test_nonuniform(self):
        from s2r_support.contact import span_end
        with self.assertRaises(ValueError):
            span_end(np.array([0,500000,2000000]))
