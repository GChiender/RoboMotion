import unittest
import numpy as np
from s2r_async.assess import eligible


class Proof(unittest.TestCase):
    def test_missing(self):
        self.assertFalse(eligible(300,1,100,3,1,0,0))

    def test_streak(self):
        self.assertFalse(eligible(300,0,100,2,1,0,0))

    def test_deadline(self):
        self.assertTrue(eligible(300,0,230,3,1,0,0))
        self.assertFalse(eligible(300,0,230.001,3,1,0,0))

    def test_warm(self):
        self.assertFalse(eligible(300,0,1,5,0,0,0))

    def test_risk(self):
        self.assertFalse(eligible(300,0,10,5,1,1,0))
        self.assertFalse(eligible(300,0,10,5,1,0,1))
