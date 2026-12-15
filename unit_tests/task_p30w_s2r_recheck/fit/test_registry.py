import unittest
from s2r_recheck import registry as r
class Index(unittest.TestCase):
    def test_primary(self):
        self.assertTrue(callable(getattr(r,'index',None)))
        self.assertEqual(r.index([dict(k='a',v=1)],['k'])[('a',)]['v'],1)
        with self.assertRaises(ValueError):r.index([dict(k='a'),dict(k='a')],['k'])
    def test_boundaries(self):
        self.assertTrue(callable(getattr(r,'relative',None)))
        with self.assertRaises(ValueError):r.relative('../run/1.npz')
        with self.assertRaises(ValueError):r.relative('/run/1.npz')
