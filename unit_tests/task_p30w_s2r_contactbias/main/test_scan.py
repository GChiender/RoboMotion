import unittest
import numpy as np
from s2r_contactbias.scan import sweep,vote,Guard
class Scan(unittest.TestCase):
    def setUp(self):
        self.pose=(2.,2.,0.)
        self.room=dict(size=(5.,6.),boxes=[])
        self.block=[[2.73,1.9,2.83,2.1,1.]]
        self.clear=sweep(self.pose,self.room,[])
        self.seen=sweep(self.pose,self.room,self.block)
    def test_range(self):
        np.testing.assert_allclose(self.clear[::90],[3,4,2,2])
        self.assertAlmostEqual(self.seen[0],.73)
        self.assertAlmostEqual(sweep((2,2,np.pi/2),self.room,self.block)[270],.73)
    def test_short(self):
        np.testing.assert_equal(self.clear,sweep(self.pose,self.room,[[2.73,1.9,2.83,2.1,.4]]))
    def test_corner(self):
        self.assertTrue(vote(self.seen,self.clear))
        x=self.clear.copy();x[0]=.7
        self.assertFalse(vote(x,self.clear))
        x[-1]=.7
        self.assertTrue(vote(x,self.clear))
    def test_no_future(self):
        g=Guard()
        self.assertFalse(g.step(0,self.seen,self.clear))
        self.assertFalse(g.step(20))
        self.assertTrue(g.step(40))
        self.assertTrue(g.step(60))
    def test_missing(self):
        g=Guard()
        with self.assertRaises(ValueError):g.step(0)
    def test_clock(self):
        g=Guard();g.step(0,self.clear,self.clear)
        with self.assertRaises(ValueError):g.step(40)
    def test_invalid(self):
        for x in [np.ones(359),np.zeros(360),np.full(360,np.nan)]:
            with self.assertRaises(ValueError):vote(x,self.clear)
