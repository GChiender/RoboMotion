import unittest
from s2r_recheck.recover import valid_pair


class Reference(unittest.TestCase):
    def test_pair(self):
        a=(300000,[1.,2.,3.14])
        b=(301000,[1.01,2.,-3.14])
        self.assertTrue(valid_pair(a,b,[1.,2.,3.14]))
        self.assertFalse(valid_pair(a,a,[1.,2.,3.14]))
        self.assertFalse(valid_pair(a,(301000,[1.2,2.,3.14]),[1.,2.,3.14]))
        self.assertFalse(valid_pair(a,b,[1.2,2.,3.14]))
        self.assertFalse(valid_pair(a,(301000,[1.,float('nan'),0]),[1.,2.,3.14]))
