import unittest
from s2r_sameworld.dynamics_grade import gate

class Groups(unittest.TestCase):
    def setUp(self):
        self.ref=dict(A=1.,B=.4)
        self.values=dict(A=.9,B=.45)
        self.axes={str(i):.5 for i in range(16)}
    def call(self,**kw):
        return gate(self.ref,kw.get('v',self.values),self.axes,kw.get('axes',dict(self.axes)),kw.get('peak',1.))
    def test_improvement(self):
        self.assertTrue(self.call())
        self.assertTrue(self.call(axes={**self.axes,'12':.55}))
    def test_tilt_limit(self):
        self.assertFalse(self.call(peak=15.))
    def test_mean_insufficient(self):
        self.assertFalse(self.call(v=dict(A=1.1,B=.1)))
        self.assertFalse(self.call(v=self.ref))
    def test_wheel_regression(self):
        self.assertFalse(self.call(axes={**self.axes,'12':.55001}))
    def test_missing(self):
        with self.assertRaises(ValueError):self.call(v=dict(A=.1))
        with self.assertRaises(ValueError):self.call(axes={k:v for k,v in self.axes.items() if k!='3'})
    def test_invalid(self):
        with self.assertRaises(ValueError):self.call(v=dict(A=-1,B=.2))
        with self.assertRaises(ValueError):self.call(peak=float('nan'))
        with self.assertRaises(ValueError):self.call(axes={**self.axes,'9':float('inf')})
