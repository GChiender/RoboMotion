import unittest
from s2r_passage.resistance import choose,bounds

class Sealed(unittest.TestCase):
    def test_only_dev(self):
        rows=[dict(series=s,slot=k,long_deg=abs(k-2),valid=True) for k in range(10) for s in ('CL2','CR1')]
        self.assertEqual(choose(rows),2)
        self.assertRaises(ValueError,choose,rows[:-1])
        self.assertRaises(ValueError,choose,[*rows,dict(rows[0],series='CL3')])
        rows[4]['valid']=False
        self.assertEqual(choose(rows),1)
    def test_no_unknown(self):
        self.assertRaises(ValueError,bounds,-1)
        self.assertRaises(ValueError,bounds,10)
