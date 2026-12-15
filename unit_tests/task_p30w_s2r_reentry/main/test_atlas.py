import unittest
from s2r_reentry import atlas

class Atlas(unittest.TestCase):
    def test_reject_mixup(self):
        for site in ('U814','V901'):
            with self.assertRaises(ValueError):atlas.check(site,[])
        with self.assertRaises(ValueError):atlas.check('U811',['left','left','right'])
        with self.assertRaises(ValueError):atlas.check('V901',['left','clear','right'])
        atlas.check('U812',['left','clear','right'])
    def test_escape(self):
        self.assertNotIn('<',atlas.encode(dict(title='</script>')))
    def test_boundaries(self):
        self.assertEqual(atlas.indices(1),[0])
        self.assertEqual(atlas.indices(15),[0,10,14])
        self.assertEqual(atlas.indices(21),[0,10,20])
        with self.assertRaises(ValueError):atlas.indices(0)
