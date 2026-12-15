import unittest
from s2r_contactbias.phase_stats import audit_pair,fields

class TestPairs(unittest.TestCase):
    def setUp(self):
        self.keys=[('X',10),('Y',10)]
        self.rows=[dict(clip=c,seed_ns=str(b),arm=s,history='1',command='b') for c,b in self.keys for s in ('gap120','four')]
    def check(self):return audit_pair(self.keys,self.rows)
    def test_counts(self):self.assertEqual(self.check(),2)
    def test_dup(self):
        self.keys.append(self.keys[0])
        with self.assertRaises(ValueError):self.check()
    def test_extra(self):
        self.rows.append(self.rows[0])
        with self.assertRaises(ValueError):self.check()
    def test_missing(self):
        self.rows.pop()
        with self.assertRaises(ValueError):self.check()
    def test_same(self):
        self.rows[0]['arm']='four'
        with self.assertRaises(ValueError):self.check()
    def test_different(self):
        self.rows[1]['history']='other'
        with self.assertRaises(ValueError):self.check()
    def test_command(self):
        self.rows[2]['command']='other'
        with self.assertRaises(ValueError):self.check()

class TestGroup(unittest.TestCase):
    def test_group(self):
        x=[dict(clip='X',hip=1),dict(clip='X',hip=2),dict(clip='Y',hip=3)]
        self.assertEqual(fields(x,'hip'),{'X':[1.,2.],'Y':[3.]})
