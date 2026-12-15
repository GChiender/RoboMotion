import unittest
import numpy as np
from s2r_firstdiv.observe import before,active,marks,maskbits
class Observe(unittest.TestCase):
    def setUp(self):
        self.t=np.arange(10,70,10,dtype='i8')
        self.u=np.zeros((10,16,6))
        self.u[3:,0,0]=1
        self.u[5:,12,2]=1
        self.u[8:,12,1]=2
    def test_same_time_not_available(self):self.assertEqual(before(self.t,np.array([30]),0,10)[0],1)
    def test_skip(self):self.assertEqual(before(self.t,np.array([35]),4,10,1)[0],1)
    def test_future_values(self):
        self.assertEqual(before(self.t,np.array([27]),0,10)[0],before(self.t[:3],np.array([27]),0,10)[0])
    def test_no_past(self):
        with self.assertRaises(ValueError):before(self.t,np.array([9]),0,10)
    def test_stale(self):
        with self.assertRaises(ValueError):before(self.t,np.array([82]),0,10)
    def test_gap_inside(self):
        with self.assertRaises(ValueError):before(np.delete(self.t,2),np.array([12,55]),0,10)
    def test_regress(self):
        with self.assertRaises(ValueError):before(self.t[::-1],np.array([52]),0,10)
    def test_lookahead(self):
        with self.assertRaises(ValueError):before(self.t,np.array([25]),-1,10)
    def test_ff_not_inference(self):self.assertEqual((np.flatnonzero(active(self.u))+1).tolist(),[3,8])
    def test_order(self):
        with self.assertRaises(ValueError):active(self.u[:,:12])
    def test_bad(self):
        self.u[-1,15,0]=np.nan
        with self.assertRaises(ValueError):active(self.u)
    def test_axis_split(self):self.assertEqual(maskbits(21),[True,False,True,False,True])
    def test_bad_mask(self):
        with self.assertRaises(ValueError):maskbits(32)
    def test_lattice(self):
        y=np.zeros((48,16,6));t=np.arange(48)*2000000
        for i in [3,13,23,28,38]: y[i:,0,0]+=1
        a=np.array([23,28,33,38])*2000000+400000
        np.testing.assert_array_equal(marks(t,y,a,np.array([1,1,0,1],bool)),[23,28,33,38])
    def test_missing_tick(self):
        y=np.zeros((48,16,6));t=np.arange(48)*2000000
        for i in [3,13,23,28,38]: y[i:,0,0]+=1
        with self.assertRaises(ValueError):marks(t,y,np.array([23,28,33,38])*2000000+400000,np.ones(4,bool))
