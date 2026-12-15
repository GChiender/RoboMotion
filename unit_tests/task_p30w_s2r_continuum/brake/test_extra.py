import unittest
import numpy as np
from s2r_continuum.brake_extra import delivery,contributions

class Delivery(unittest.TestCase):
    def test_keep_latest(self):
        tx=np.array([0,2,4,6,8,10,12,14])*1000000
        grid=np.arange(14)*1000000
        a=tx.searchsorted(grid,'right')-1
        b=tx.searchsorted(grid-5000000,'right')-1
        tape=lambda k:np.broadcast_to(k[:,None,None],(len(grid),16,6))
        u=delivery(8,'edge',grid,tx,6000000,tape(a),tape(b))
        np.testing.assert_array_equal(u[:,15,0],[0,0,1,1,2,2,2,2,2,2,2,3,3,4])
        np.testing.assert_array_equal(u[:,:15],tape(a)[:,:15])

class Shares(unittest.TestCase):
    def test_interaction(self):
        # 8 for RR alone plus 4 when RR and FL both enabled.
        x=np.array([(8 if mask&8 else 0)+(4 if mask&8 and mask&1 else 0) for mask in range(16)])
        np.testing.assert_allclose(contributions(x),[2,0,0,10])

class Errors(unittest.TestCase):
    def test_missing(self):
        for x in [np.zeros(15),np.full(16,np.nan)]:
            with self.assertRaises(ValueError):contributions(x)

    def test_negative(self):
        x=np.array([-24-mask.bit_count() for mask in range(16)])
        np.testing.assert_allclose(contributions(x),[-1]*4)

    def test_reject(self):
        tx=np.arange(8,dtype=np.int64)
        v=np.zeros((8,16,6))
        for z,mode,h in [(16,'all',5),(1,'edge',0),(1,'invalid',3)]:
            with self.assertRaises(ValueError):delivery(z,mode,tx,tx,h,v,v)
