import unittest
from s2r_contactbias.order import choose
class Selection(unittest.TestCase):
    def setUp(self):
        self.a=[({'site':x,'case':y},[]) for x in ['P1','P2'] for y in ['clear','range']]
    def test_site(self):
        self.assertEqual(choose('P1',self.a),self.a[:2])
    def test_all(self):
        self.assertEqual(choose('all',self.a),self.a)
    def test_partial(self):
        for rows in [[],self.a[:1],self.a[:1]*2,self.a[:2]*2]:
            with self.assertRaises(ValueError):choose('P1',rows)
    def test_block(self):
        for token in ['live','device','../','P3']:
            with self.assertRaises(ValueError):choose(token,self.a)
