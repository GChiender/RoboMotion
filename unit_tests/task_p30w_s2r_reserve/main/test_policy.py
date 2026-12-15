import unittest
import numpy as np
from s2r_reserve.policy import brake

class Brake(unittest.TestCase):
    def setUp(self):
        self.raw=np.zeros((16,6))
        self.raw[-4:,1]=[5.,-3.,3.,-3.]
        self.raw[-4:,4:]=[3.,60.]
        self.v=np.array([2.,-7.,-2.,0.])
        self.u=np.array([.1,0,0])

    def test_reduction(self):
        before=self.raw.copy()
        a=brake(self.raw,self.v,self.u,True,.5)
        np.testing.assert_array_equal(a[-4:,1],[4.,-1.5,3.,-3.])
        np.testing.assert_array_equal(self.raw,before)
        a[-4:,1]=before[-4:,1]
        np.testing.assert_array_equal(a,self.raw)

    def test_passthrough(self):
        for flag,u,k in ((False,self.u,.5),(True,self.u,0.),(True,np.zeros(3),1.)):
            np.testing.assert_array_equal(brake(self.raw,self.v,u,flag,k),self.raw)

    def test_contract(self):
        for k in (-1,1.01,True,float('nan')):
            with self.assertRaises(ValueError): brake(self.raw,self.v,self.u,True,k)
        for v in (self.v[:3],np.array([0.,0.,0.,np.nan])):
            with self.assertRaises(ValueError): brake(self.raw,v,self.u,True,.5)
