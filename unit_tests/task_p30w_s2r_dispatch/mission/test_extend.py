import unittest
from s2r_dispatch.extend import sustained

class AfterStop(unittest.TestCase):
    def test_inclusive_endpoints(self):
        self.assertFalse(sustained([True]*101))
        self.assertTrue(sustained([True]*102))
    def test_interrupted(self):
        self.assertFalse(sustained([True]*1000+[False]+[True]*101))
        self.assertTrue(sustained([False]+[True]*102))
