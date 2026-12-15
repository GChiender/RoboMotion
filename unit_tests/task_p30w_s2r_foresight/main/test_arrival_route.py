from unittest import TestCase
from copy import deepcopy
from s2r_foresight.run import bank
from s2r_foresight.approach import extend

class Extended(TestCase):
    def test_approach(self):
        b=bank()
        for s in ['J504','J506']:
            c=b['closures'][s]
            original=deepcopy(c)
            p=extend(b['maps'][s],c)
            self.assertEqual(c,original)
            self.assertEqual(p['legs'][2][-2],[16.4,8.4])
            p['legs'][2][-2]=[16.2,8.8]
            self.assertEqual(c,p)
    def test_unsupported(self):
        b=bank()
        with self.assertRaises(ValueError):extend(b['maps']['J533'],b['closures']['J533'])
