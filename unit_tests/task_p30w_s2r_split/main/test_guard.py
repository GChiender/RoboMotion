import unittest
from s2r_split.guard import wait
class Signal:
    def __init__(self,ok=True):self.n=0;self.ok=ok
    def wait(self,timeout=None):
        assert 0<timeout<20
        self.n+=1
        return self.ok
class Gate(unittest.TestCase):
    def test_tight(self):
        a=Signal()
        self.assertTrue(wait(1,[150000000],[a],True))
        self.assertEqual(a.n,1)
    def test_before(self):
        s=Signal()
        for i,x,l in [(0,[],True),(1,[149999999],True),(1,[166000000],False)]:
            self.assertFalse(wait(i,x,[s],l))
        self.assertEqual(s.n,0)
    def test_missing(self):
        with self.assertRaises(TimeoutError):wait(1,[155000000],[Signal(False)],True)
    def test_bad(self):
        for q in (True,None,0.,-1):
            with self.assertRaises(ValueError):wait(1,[q],[Signal()],True)
