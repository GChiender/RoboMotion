import unittest
from s2r_newaisle import design as d
class Suite(unittest.TestCase):
    def test_cross(self):
        ids=[d.roster(k) for k in range(32)]
        self.assertEqual(len({x[0] for x in ids}),32)
        self.assertEqual(len({(x[1],x[2]) for x in ids}),32)
        self.assertEqual([x[3] for x in ids].count('gpt'),16)
    def test_bounds(self):
        for n in (-1,32,False,2.0):
            with self.assertRaises(ValueError):d.roster(n)
    def test_geometry(self):
        for n in (0,3,14,31):
            m,c,r=d.one(n)
            self.assertEqual(m['id'],r['site'])
            self.assertEqual(m['start'],c['legs'][-1][-1])
            self.assertTrue(d.allowed(m,c))
            self.assertFalse(d.allowed(m,dict(c,legs=c['legs'][:-1])))
            wrong=dict(m,points=[[0,0]]+m['points'][1:])
            self.assertFalse(d.allowed(wrong,c))
    def test_id(self):
        with self.assertRaises(ValueError):d.unique([('a','xx','s1'),('b','xx','s2')])
        with self.assertRaises(ValueError):d.unique([('a','aa','s1'),('b','bb','s1')])
        self.assertTrue(d.unique([('a','aa','s1'),('b','bb','s2')]))
