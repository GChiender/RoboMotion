from unittest import TestCase
from s2r_mapshift.contact_review import split,phase

class Split(TestCase):
    def test_height(self):
        self.assertEqual(split(1.,4.,9.),(3.,5.,8.))
    def test_signed(self):
        self.assertEqual(split(-.5,0,-1.),(.5,-1.,-.5))
    def test_nan(self):
        with self.assertRaises(ValueError):split(1.,float('nan'),3.)
    def test_gate_dates(self):
        self.assertEqual(phase(80,0,40),0.)
        self.assertEqual(phase(0,-1,0),None)
        self.assertEqual(phase(120,19,21),9.5)
    def test_invalid(self):
        for x in [(0,0,40),(1,-1,40),(100,2,39),(1,40,1)]:
            with self.assertRaises(ValueError):phase(*x)
