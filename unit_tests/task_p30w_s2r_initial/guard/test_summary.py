import unittest
import numpy as np
from s2r_initial import guard_tables as g

class Independent(unittest.TestCase):
    def test_full_recovery(self):
        q=np.zeros((300,13));ob=np.ones((300,20));ob[:,11]=0.;ob[:,18]=0.
        self.assertTrue(g.resume_check(q,ob,250,40))
        q[126,8]=.011
        self.assertFalse(g.resume_check(q,ob,250,40))
        q[126,8]=0.;ob[150,11]=1.
        self.assertFalse(g.resume_check(q,ob,250,40))
        ob[150,11]=0.
        self.assertFalse(g.resume_check(q,ob,250,41))
