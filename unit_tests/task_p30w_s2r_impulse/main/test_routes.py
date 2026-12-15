import unittest
import numpy as np
from s2r_impulse.routes import schedule

class Schedule(unittest.TestCase):
    def test_switch(self):
        x=np.arange(96).reshape(16,6)
        y=-x-1
        spans=schedule(x,y)
        self.assertEqual([(a,b) for _,a,b in spans],[(0,8),(8,40)])
        actual=np.vstack([np.repeat(row[None],b-a,axis=0) for row,a,b in spans])
        expected=np.tile(x,(40,1,1))
        expected[:8,:4]=y[:4]
        expected[:8,12:]=y[12:]
        np.testing.assert_array_equal(actual,expected)
    def test_bad(self):
        with self.assertRaises(ValueError):schedule(np.zeros((15,6)),np.ones((15,6)))
