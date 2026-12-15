import unittest
from s2r_initial.autonomous_review import selected,comparison
from s2r_initial.autonomous import align_shift

class Selection(unittest.TestCase):
    def test_prior(self):
        self.assertEqual(align_shift(-1500000),-3)
        self.assertEqual(align_shift(1000000),-18)
        self.assertEqual(align_shift(0),0)
    def test_order(self):
        src={'fixed':dict(mode='all',tick=0),'adjusted':dict(mode='idle',tick='prior'),
             'selected':dict(mode='recent',tick=-8)}
        got=selected(src,-3)
        self.assertEqual(got['adjusted'],('idle',-3))
        self.assertEqual(got['selected'],('recent',-8))
        self.assertEqual(got['baseline'],('reset',0))
    def test_invalid(self):
        with self.assertRaises(ValueError):comparison({},'D1','all')
