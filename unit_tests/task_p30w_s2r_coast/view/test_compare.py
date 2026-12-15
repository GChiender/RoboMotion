import numpy as np
import unittest
from s2r_coast import compare_view as view


class Compare(unittest.TestCase):
    def test_wrap(self):
        a=np.deg2rad([179.,-179.,-178.,179.])
        r=view.coast(np.array([1,0,0,0]),np.r_[a[0],a],0,4)
        self.assertEqual(r['start'],20)
        self.assertAlmostEqual(r['peak'],3.,places=4)
        self.assertAlmostEqual(r['end'],0.,places=4)

    def test_zero_only(self):
        self.assertIsNone(view.coast(np.zeros(3),np.arange(4),0,3))

    def test_last_stop(self):
        r=view.coast(np.array([1,0,0,1,0]),np.deg2rad([0.,0.,12.,8.,2.,1.]),0,5)
        self.assertEqual(r['start'],80)
        self.assertAlmostEqual(r['end'],-1.,places=4)

    def test_cross_step(self):
        cmd=np.array([1,0,0,0,0,1])
        stage=np.array([0,0,0,1,1,1])
        yaw=np.deg2rad([0.,1.,2.,3.,4.,5.,8.])
        old=view.connected_stop(cmd,yaw,stage,0,3)
        new=view.connected_stop(cmd,yaw,stage,3,5)
        self.assertFalse(old['inherited'])
        self.assertTrue(new['inherited'])
        self.assertEqual(old['peak'],4.)
        self.assertEqual(old['step_end_ms'],40)
        self.assertEqual(old['deg'],new['deg'])
        self.assertEqual(new['origin'],0)
        self.assertEqual(new['until'],100)

    def test_gap(self):
        with self.assertRaises(ValueError):
            view.coast(np.arange(4),np.zeros(4),0,4)
