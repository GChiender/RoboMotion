import unittest
from review import faults,spans,overlap
M=1000000

class Test(unittest.TestCase):
    def test_t1(self):
        self.assertEqual(faults('imu',10*M,20*M),[])
        self.assertEqual(faults('imu',5*M,20*M+1),['host'])
        self.assertEqual(faults('state',4*M+1,0),['board'])
        self.assertEqual(faults('target',0,-1),['board','host'])
    def test_t2(self):
        z=[(0,0,0),(.1,0,-1),(0,0,-1),(0,0,.2),(0,0,0),(0,.2,0)]
        r=spans([(i*M,i*M+1,*v) for i,v in enumerate(z)])
        self.assertEqual([(a['first'],a['after'],a['direction'],a['return_zero']) for a in r],[(1,3,'CW',False),(3,4,'CCW',True),(5,6,'XY',False)])
    def test_t3(self):
        self.assertTrue(overlap(9,21,10,20))
        self.assertFalse(overlap(3,10,10,20))
        self.assertFalse(overlap(20,22,10,20))
    def test_t4(self):
        self.assertEqual(spans([(1,2,0.,0.,-0.)]),[])
