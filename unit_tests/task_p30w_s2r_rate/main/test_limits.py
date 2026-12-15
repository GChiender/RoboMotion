import unittest
from s2r_rate.bound import limits
M=1000000
class Bounds(unittest.TestCase):
    def test_translate(self):
        def a(p,q):return dict(prior=p*M,dq=q*M,rx=(q+12)*M,commit=(q+92)*M)
        self.assertEqual(limits([a(-102,32),a(-6,97),a(64,154)]),(16*M,28*M,47*M))
    def test_invalid(self):
        with self.assertRaises(ValueError):limits([{}])
        with self.assertRaises(ValueError):
            limits([dict(rx=15,dq=5),dict(rx=15,dq=7)])
