import unittest
import numpy as np
from s2r_newaisle.closed import arm,inject

class Closed(unittest.TestCase):
    def test_C1_cases(self):
        self.assertEqual(arm('K632',10),('right',10))
        self.assertEqual(arm('K632',18),('right',18))
        self.assertEqual(arm('K610',12),('left',12))
    def test_C1_exclusions(self):
        for pair in [('K632',1),('K610',18),('K630',10),('K630',0),('K632',True)]:
            with self.assertRaises(ValueError):arm(*pair)
    def test_C2_strip(self):
        x=np.arange(54*96*3,dtype=np.uint8).reshape(54,96,3);d=255-x
        for side,w in [('right',10),('left',12),('right',0)]:
            y=inject(x,d,side,w)
            self.assertEqual(np.count_nonzero(y!=x),54*w*3)
            if w:self.assertTrue(np.array_equal(y[:,0 if side=='left' else -1],d[:,0 if side=='left' else -1]))
    def test_C2_bad(self):
        x=np.empty((54,96,3),np.uint8)
        for z in [x[0],x.astype(float)]:
            with self.assertRaises(ValueError):inject(x,z,'left',12)

class Timestamps(unittest.TestCase):
    def test_C2_clock(self):
        from s2r_newaisle.closed import Fault
        fault=Fault(12948,'left',12)
        for i in range(146):
            x=np.full((54,96,3),i,np.uint8)
            front=fault.frame(0,x)
            self.assertEqual(front[0,0,0],92 if 93<=i<144 else i)
            self.assertEqual(front[0,12,0],i)
            self.assertTrue(np.array_equal(fault.frame(1,x),x))
        with self.assertRaises(ValueError):fault.frame(2,x)
    def test_C3_in_zone(self):
        from s2r_newaisle.closed_metrics import measure
        zone=np.zeros(40*30+1,bool)
        zone[1050:1070]=True
        quiet=np.zeros(30,bool)
        self.assertEqual(measure(zone,quiet), (525.,0.,525.))
        quiet[26]=True
        self.assertEqual(measure(zone,quiet),(-15.,10.,-15.))
        quiet[:]=False; quiet[0]=True
        self.assertEqual(measure(zone,quiet),(505.,0.,505.))
    def test_C3_empty(self):
        from s2r_newaisle.closed_metrics import measure
        self.assertEqual(measure(np.zeros(81,bool),np.ones(2,bool)),(None,0.,None))
    def test_C3_late(self):
        from s2r_newaisle.closed_metrics import measure
        zone=np.zeros(1201,bool);zone[1001:1022]=True
        body=np.zeros(30,bool);body[29]=True
        self.assertEqual(measure(zone,body),(500.5,0.,-99.5))
