import unittest
import copy
from s2r_transfer import stand,lag,calf
class TestLag(unittest.TestCase):
    def test_only_two(self):
        self.assertTrue(callable(getattr(lag,'config',None)))
        old=stand._load(stand.SOURCE)[0]['effective_parameters']
        saved=copy.deepcopy(old)
        p=lag.config(old,9)
        self.assertEqual(old,saved)
        self.assertEqual(set(calf.NAMES),{n for n in saved if saved[n]!=p[n]})
        self.assertEqual([p[n]['delay_ms'] for n in calf.NAMES],[9,9])
        for x in (3.5,-1,13):
            with self.assertRaises(ValueError):lag.config(old,x)
