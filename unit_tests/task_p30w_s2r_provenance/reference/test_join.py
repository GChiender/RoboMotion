import unittest
from s2r_provenance.reference_join import join,gap_bound
M=1_000_000
def row(i,t,u,r):
    return dict(seq=i,t=t*M,error=u*M,rx=r*M)
class Match(unittest.TestCase):
    def test_gaps(self):
        self.assertEqual(gap_bound([(0,30,1),(1_000_000,1_000_130,2)],10),(87,0,1))
        self.assertEqual(gap_bound([(0,130,2),(1_000_000,1_000_030,1)],10),(87,0,1))
    def test_future(self):
        a,b=row(0,20,0,22),row(1,21,0,100)
        self.assertEqual(join(40*M,21*M,0,[a,b]),(0,None))
    def test_uncertain(self):
        self.assertEqual(join(40*M,21*M,1*M,[row(0,20,2,25)]),(None,'no_causal_sample'))
    def test_reference_delta(self):
        self.assertEqual(join(40*M,24*M,0,[row(0,20,0,25)]),(0,None))
        self.assertEqual(join(40*M,24*M+1,0,[row(0,20,0,25)]),(0,'alignment'))
    def test_end(self):
        self.assertEqual(join(40*M,20*M,1,[]),(None,'missing'))
    def test_error(self):
        self.assertEqual(join(40*M,21*M,1*M,[row(0,18,1,25)]),(0,'alignment'))
    def test_earlier(self):
        self.assertEqual(join(40*M,21*M,0,[row(0,20,0,22),row(1,21,1,28)]),(0,None))
