import numpy as np
import unittest
from s2r_initial import asym_eval as q
from s2r_initial import asym as a

class Regression(unittest.TestCase):
    def test_axes(self):
        v=(4.,1.,.59,.1,1.,.2)
        m=q.ablations(v)
        self.assertEqual(tuple(m['full']),v)
        self.assertEqual(tuple(m['mirror']),(4.,-1.,.59,-.1,1.,-.2))
        self.assertEqual(tuple(m['common']),(4.,0.,.59,0.,1.,0.))
        self.assertEqual(tuple(m['hip']),(4.5,0.,.59,.1,1.,0.))

    def test_clock(self):
        x=np.array([10,30,50,70,90],dtype=np.int64)+10**18
        y=np.array([16.,17.,18.,19.,23.])
        self.assertAlmostEqual(q.increment(x,y,10**18+20,10**18+80),4.5)
        with self.assertRaises(ValueError):q.increment(x,y,10**18,10**18+30)
