import unittest
import numpy as np
from s2r_reentry import arrival

class TestExtension(unittest.TestCase):
    def test_remote(self):
        conf=dict(target=True,kind='sudden',at=0,start=4000,anchor=[0.,0.,0.],side=1,distance=0.)
        q=np.zeros((8401,7));q[:,3]=1.;q[:,1]=-3.
        self.assertEqual(arrival.world(conf,q,3648)[0],352.)
        self.assertIsNone(arrival.world(conf,q,1648)[0])
    def test_splice(self):
        conf=dict(target=True,kind='sudden',at=0,start=4000,anchor=[0.,0.,0.],side=-1,distance=0.)
        q=np.zeros((8401,7));q[:,3]=1.;q[:,1]=.905
        a=arrival.world(conf,q,3648)
        b=arrival.world(conf,q,1648)
        np.testing.assert_array_equal(a[2][4704:],b[2][4704:])
    def test_empty(self):
        conf=dict(target=False,kind='empty',at=0,start=4000,anchor=[0.,0.,0.],side=1,distance=0.)
        q=np.zeros((8900,7));q[:,3]=1.
        self.assertEqual(arrival.world(conf,q,3648)[3],None)
