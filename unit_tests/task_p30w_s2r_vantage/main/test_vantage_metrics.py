from unittest import TestCase
import numpy as np
from s2r_vantage.metrics import stationary


class Criteria(TestCase):
    def test_two_levels(self):
        a=np.zeros((5,40))
        self.assertTrue(stationary(520.,*a))
        a[3,1]=1
        self.assertFalse(stationary(520.,*a))
        a[3,1]=0
        a[2,26]=1
        self.assertTrue(stationary(520.,*a))
        self.assertFalse(stationary(520.5,*a))

    def test_clock(self):
        a=np.zeros((5,40))
        self.assertFalse(stationary(499.5,*a))
        self.assertTrue(stationary(500,*a))
        a[0,10]=.01001
        self.assertFalse(stationary(500,*a))
