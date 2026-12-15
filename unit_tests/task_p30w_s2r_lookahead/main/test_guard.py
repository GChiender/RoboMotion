import unittest
from s2r_lookahead.guard import Stop
class Boundary(unittest.TestCase):
    def test_heading(self):
        for a in [-1,1]:
            v=Stop()
            self.assertTrue(v.sample(0,a*1.049,False,True,True,False))
            self.assertFalse(v.sample(200,a*1.05,False,True,True,False))
            for i in range(400,3400,200):self.assertFalse(v.sample(i,a,True,True,True,False))
            self.assertTrue(v.sample(3400,a,True,True,True,False))
    def test_interrupted(self):
        v=Stop()
        for t in range(0,5800,200):
            self.assertFalse(v.sample(t,1.4,True,True,t!=2600,False))
        self.assertTrue(v.sample(5800,1.4,True,True,True,False))
    def test_no_clear(self):
        v=Stop()
        for i in range(80):self.assertFalse(v.sample(i*200,1.4,True,False,False,False))
    def test_fault(self):
        for bad in [-1,0,201]:
            s=Stop()
            s.sample(0,0.,True,True,True,False)
            self.assertFalse(s.sample(bad,0.,True,True,True,False))
            self.assertFalse(s.sample(400,0.,True,True,True,False))
    def test_malformed(self):
        self.assertFalse(Stop().sample(0,float('nan'),True,True,True,False))
