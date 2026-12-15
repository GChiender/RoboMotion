import unittest
from s2r_coast import single

class One(unittest.TestCase):
    def test_bad_scope(self):
        for args in [('T700','pulse','clear'),('T717','live','clear'),
                     ('S601','pulse','../../'),('S601','predict','clear'),('T704','pulse','right')]:
            with self.assertRaises(ValueError):single.plan(*args)
    def test_refs(self):
        for args in [('T712','predict','clear'),('T712','straight','clear'),
                     ('S606','pulse','left'),('S620','pulse','plusfast')]:
            cfg,keys,expected=single.plan(*args)
            self.assertEqual(len(keys),1 if args[-1]=='clear' else 2)
            self.assertEqual(expected['site'],args[0])
            self.assertIn(keys[-1],cfg['jobs'])
            self.assertEqual(keys[0][1],'avoid_clear')
