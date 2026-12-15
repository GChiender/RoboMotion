import unittest,numpy as np
from s2r_margin.reserve import Reserve
class Case(unittest.TestCase):
    def setUp(self):
        self.c=Reserve('ramp')
        self.q=np.ones(4)*14;self.z=np.zeros(3)
        self.u=np.zeros((16,6));self.u[-4:,4:]=[12.,60.]
    def tick(self,ang=0.,x=0.,v=0.,target=(0.,0.)):
        self.c.observe(x,0.,np.radians(ang),target,0.)
        return self.c.apply(self.z,self.q,np.full(4,v),self.u)[-4:,2]
    def test_heading(self):
        self.tick()
        for t in [3.,4.,4.09]:np.testing.assert_array_equal(self.tick(t),np.zeros(4))
        out=self.tick(4.2)
        self.assertTrue((out*np.array([1,-1,1,-1])>0).all())
        self.assertLessEqual(abs(out).max(),.12)
        for _ in range(40):
            x=self.tick(8)
            self.assertLessEqual(abs(x).max(),1.2)
            self.assertLessEqual(abs(x-out).max(),.1200001)
            out=x
    def test_far(self):
        for t in range(30):self.assertFalse(self.tick(t,target=(2.,2.)).any())
    def test_translation(self):
        for _ in range(40):self.assertFalse(self.tick(v=.08).any())
        self.assertTrue((self.tick(x=.038,v=.06)<0).all())
    def test_missing(self):
        self.tick()
        with self.assertRaises(ValueError):self.c.apply(self.z,self.q,np.zeros(4),self.u)
    def test_bad(self):
        with self.assertRaises(ValueError):self.tick(np.inf)
