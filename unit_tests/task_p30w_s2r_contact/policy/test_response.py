import unittest
import numpy as np
from s2r_contact.policy_response import pulse
from s2r_contact.policy_forecast import Inputs


class Response(unittest.TestCase):
    def test_single(self):
        a=Inputs(*[np.zeros((8,n)) for n in (3,3,16,16,16)])
        b=Inputs(*[np.ones((8,n)) for n in (3,3,16,16,16)])
        p=pulse(a,b,3,4)
        self.assertEqual(p.q.sum(),4.)
        self.assertEqual(p.q[3,12:].sum(),4.)
        self.assertEqual(p.previous.sum(),0.)
        self.assertEqual(p.omega.sum(),0.)
        self.assertEqual(a.q.sum(),0.)
