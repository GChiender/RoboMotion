import unittest
from s2r_sentinel import audit

class Audit(unittest.TestCase):
    def test_los(self):
        walls=[[1.,1.,2.,2.,1.]]
        self.assertFalse(audit.line(walls,(0,0),(3,3)))
        self.assertFalse(audit.line(walls,(1.,0),(1.,2.)))
        self.assertTrue(audit.line(walls,(.9,.1),(.9,3.)))
        self.assertTrue(audit.line(walls,(0,0),(.9,.9)))
    def test_sweeps(self):
        self.assertFalse(audit.both(3000,[3100,3200]))
        self.assertTrue(audit.both(3000,[2200,5540]))
        self.assertFalse(audit.both(3000,[3100,6980]))
