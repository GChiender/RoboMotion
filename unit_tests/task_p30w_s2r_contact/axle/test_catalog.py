import unittest
from s2r_contact import catalog as c

class Collection(unittest.TestCase):
    def test_unique(self):
        with self.assertRaises(ValueError):c.check([dict(id='a'),dict(id='a')],('id',))
    def test_name(self):
        with self.assertRaises(ValueError):c.relative('../unmanaged')
        with self.assertRaises(ValueError):c.relative('/unmanaged')
        self.assertEqual(str(c.relative('视觉/一.npz')),'视觉/一.npz')
