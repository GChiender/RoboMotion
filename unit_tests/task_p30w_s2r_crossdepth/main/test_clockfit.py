import unittest
from s2r_crossdepth import clockfit as c
class Clock(unittest.TestCase):
    def test_last_dequeued(self):
        self.assertEqual(c.pair(100.,105.,209.,213.),(5.,113.))
        self.assertEqual(c.pair(100.,106.,219.,200.),(6.,119.))
    def test_invalid(self):
        with self.assertRaises(ValueError):c.pair(30.,32.,25.,40.)
        with self.assertRaises(ValueError):c.pair(1.,3.,4.,float('nan'))
        self.assertEqual(c.tick(20*c.NS),20)
        self.assertEqual(c.tick(20*c.NS+1),40)
    def test_pose(self):
        import numpy as np
        q=np.array([[0,0,0,1.,0,0,0],[2,3,4,-1.,0,0,0]])
        np.testing.assert_equal(c.interp(q,10*c.NS),[1,1.5,2,1,0,0,0])
        with self.assertRaises(ValueError):c.interp(q,-1)
        with self.assertRaises(ValueError):c.interp(q,20*c.NS)
    def test_pin(self):
        rows=c.table()
        self.assertEqual([len(c.align(rows,w)) for w in c.WINDOWS],[100,102,100,99])
        self.assertTrue(all(0<r['offset_ms']<r['lag_ms'] for r in rows))
        first=c.fit(rows)[4]
        self.assertEqual((first['n'],first['d7_value']),(301,5.264))
        self.assertLess(first['d7_mae'],first['old_mae'])
