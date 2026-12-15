import unittest
from s2r_provenance.window import Pending
class WindowTests(unittest.TestCase):
    def window(self,d=3,n=101,noise=0):
        p=Pending(d)
        for j in range(n):
            result=p.step(20*j,[1.,2.+noise*(j%2)],True,0)
        return p,result
    def test_same(self):self.assertEqual(self.window()[1],'constant')
    def test_before(self):self.assertIsNone(self.window(n=100)[1])
    def test_open(self):
        p=Pending(3)
        self.assertIsNone(p.step(2000,[0.,0.],False,0))
        self.assertIsNone(p.step(2020,[0.,0.],True,None))
    def test_short(self):self.assertEqual(Pending(3).step(2000,[0.,0.],True,0),'history')
    def test_gap(self):
        p,_=self.window(n=99)
        self.assertEqual(p.step(2000,[0.,0.],True,0),'gap')
    def test_classification(self):
        self.assertEqual(self.window(3,noise=.0002)[1],'constant')
        self.assertIsNone(self.window(4,noise=.0002)[1])
    def test_latch(self):
        p,r=self.window()
        self.assertEqual(p.step(2020,[5.,1.],False,None),r)
    def test_bad_precision(self):
        with self.assertRaises(ValueError):Pending(12)
