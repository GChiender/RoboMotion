import unittest
import numpy as np
from s2r_cycle import outage as o
class Outage(unittest.TestCase):
    def test_end_window(self):
        self.assertTrue(callable(o.quiet))
        v=np.tile([.01,.05],(30,1))
        self.assertTrue(o.quiet(v))
        self.assertFalse(o.quiet(v[:24]))
        v[5,1]+=.000001
        self.assertFalse(o.quiet(v))
        v[5,1]=np.nan
        self.assertFalse(o.quiet(v))
    def test_stop_latched(self):
        self.assertTrue(callable(o.stays))
        x=np.zeros((60,3))
        x[10,2]=.35
        self.assertTrue(o.stays(11,x,['REVIEW']*3))
        self.assertFalse(o.stays(10,x,['REVIEW']*3))
        self.assertFalse(o.stays(11,x,['REVIEW','RUNNING']))
        self.assertFalse(o.stays(11,x,[]))
