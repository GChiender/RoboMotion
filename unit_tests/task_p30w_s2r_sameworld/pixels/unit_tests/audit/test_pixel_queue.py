import unittest
from s2r_sameworld.pixels_spare import choose
from s2r_sameworld.pixels import JOBS

class Spare(unittest.TestCase):
    def test_no_backlog(self):
        self.assertEqual(choose(JOBS[:9],set(),6),[])
        self.assertEqual(choose(JOBS[:10],{JOBS[1]},6),[])

    def test_avoid_heads_and_claims(self):
        self.assertEqual(choose(JOBS[:13],{JOBS[12]},5),[JOBS[11],JOBS[10],JOBS[9]])
        self.assertEqual(choose(JOBS[:18],{JOBS[17]},2),[JOBS[16],JOBS[15]])
