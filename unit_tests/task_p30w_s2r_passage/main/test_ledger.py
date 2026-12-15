import unittest
import numpy as np
from s2r_passage.field import cross

from s2r_passage.measure import truth

class Independent(unittest.TestCase):
    def test_grid(self):
        for sign in (-1,1):
            for speed in (0.,.8,1.25):
                c=dict(side=sign,start=3123,anchor=[1.2,4.,0.],kind='sudden',target=True,distance=1.4,speed=speed)
                clock=np.arange(3000,8200,.5)
                x,y,p=truth(c,clock)
                values=[cross(c,True,t) for t in clock]
                self.assertTrue(np.array_equal(p,[v is not None for v in values]))
                self.assertTrue(np.allclose(np.array([v for v in values if v]),np.array([x[p],y[p]]).T,atol=1e-12,rtol=0))
