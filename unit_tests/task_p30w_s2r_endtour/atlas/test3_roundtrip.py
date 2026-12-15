import unittest
from s2r_endtour.atlas import Plan
class Exact(unittest.TestCase):
    def test_preserves_decimal(self):
        s=dict(size=[16.,8.],start=[7.800000000000001,4.8],
            points=[[14.2,1.],[1.,1.],[14.,7.]],boxes=[[10.,2.9,11.,5.,1.]])
        route=Plan(s).path(0,1)
        self.assertEqual(route[0],s['start'])
        self.assertEqual(route[-1],s['points'][0])
