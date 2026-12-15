import unittest
import numpy as np
from s2r_rgb import contact as c

class Reports(unittest.TestCase):
    def test_agree(self):
        self.assertTrue(callable(getattr(c,'combine',None)))
        d=dict(gap=np.array([.0005,.0006,.0007,.003]),balance=np.array([90.,100.,5.,80.]),command=np.array([90.,75.,5.,105.]))
        a=c.combine(d,dict(gap=.0005,balance=90.,command=90.))
        self.assertEqual(a['agreement'].tolist(),[1,-1,0,-1])
    def test_choose(self):
        self.assertTrue(callable(getattr(c,'select',None)))
        p=np.array([0,1,0,1]*8)
        row=c.select('gap',np.where(p,.0005,.0009),p)
        self.assertEqual(row['best'],.0005)
        with self.assertRaises(ValueError):c.select('gap',p,p*0)
    def test_direction(self):
        self.assertTrue(callable(getattr(c,'windows',None)))
        stamps=np.arange(0,22_000_000_000,2_000_000)
        x=c.windows(stamps,np.array([[0,10_000_000_000],[11_000_000_000,21_000_000_000]]))
        self.assertEqual(np.sum(x['CCW']),4000)
        self.assertEqual(np.sum(x['CW']),4000)
        self.assertFalse(np.any(x['CCW']&x['CW']))
