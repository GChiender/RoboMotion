import unittest
from s2r_refuge.atlas import line, combine

class Atlas(unittest.TestCase):
    def test_keep_endpoints(self):
        r=[[t,t/100,0] for t in range(20,2061,20)]
        self.assertEqual(line(r),[[20,0.2,0],[1020,10.2,0],[2020,20.2,0],[2060,20.6,0]])
        self.assertEqual(line(r[:1]),[[20,0.2,0]])
    def test_mismatch(self):
        r={'site':'R501','case':'link','status':'REVIEW','verified':'True'}
        self.assertRaises(ValueError,combine,{'R501'},[r,r])
        self.assertRaises(ValueError,combine,{'R501'},[r])
        self.assertRaises(ValueError,combine,{'R501'},[r,dict(r,case='nominal',status='COMPLETED',site='R502')])
