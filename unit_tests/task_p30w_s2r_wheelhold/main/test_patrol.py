import unittest
from s2r_wheelhold.patrol import admissible
class Patrol(unittest.TestCase):
 def test_roster(self):
    self.assertTrue(admissible('C05_v100','K632'))
    self.assertFalse(admissible('C05_v100','K633'))
 def test_transfer(self):
    self.assertFalse(admissible('loss075_firm','K608'))
    self.assertTrue(admissible('loss075_firm','K614'))
 def test_exclusion(self):
    for v in ['live','../','robot','C25_v100']:self.assertFalse(admissible(v,'K601'))
 def test_ref(self):
    self.assertFalse(admissible('SR9','K632'))
    self.assertTrue(admissible('SR9','K614'))
