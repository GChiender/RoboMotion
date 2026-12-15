import unittest
from s2r_split.early import window,needed
class Early(unittest.TestCase):
    def test_signed_deadline(self):
        self.assertEqual(needed(15_000_000,265_000_000),(5_000_000,19_000_000))
        self.assertEqual(needed(15_000_000,240_000_000),(0,0))
    def test_preserve_prior(self):
        self.assertEqual(window(50,60,60,60,55),(10,5))
        self.assertEqual(window(60,50,60,60,65),(10,0))
        self.assertEqual(window(60,60,60,60,51),(0,0))
    def test_misalignment(self):
        for pair in [(50,62),(60,61),(50,51)]:
            self.assertEqual(window(*pair,60,60,48),(0,0))
        self.assertEqual(window(50,60,60,61,40),(0,0))
    def test_bad_stamp(self):
        for bad in (-1,True,1.25):
            with self.assertRaises(ValueError):window(bad,50,50,50,0)
