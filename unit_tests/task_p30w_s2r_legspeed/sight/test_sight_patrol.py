import unittest
from s2r_legspeed.sight_patrol import inputs, CASES, parse, optics
class Dispatch(unittest.TestCase):
    def test_selection(self):
        self.assertEqual(len(inputs()),34*8)
        self.assertEqual(len(inputs('P41','clear')),1)
        self.assertEqual(len(inputs('P75','all')),len(CASES))
        with self.assertRaises(ValueError):inputs('P404','clear')
        with self.assertRaises(ValueError):inputs('P41','unsafe')
        with self.assertRaises(ValueError):parse(['out','15'])

    def test_sources(self):
        for case in CASES:
            side=optics(case,True)
            self.assertEqual(side[0],case!='low')
            self.assertEqual(side[1],case=='common_low')
            post=optics(case,False)
            self.assertEqual(post,(case!='low',False))
