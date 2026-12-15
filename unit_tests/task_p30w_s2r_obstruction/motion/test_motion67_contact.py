import unittest
import numpy as np
from s2r_obstruction.motion import MS, states, advance

class States(unittest.TestCase):
    def setUp(self):
        self.a=np.array([[.001,1.,4.,3.],[-.002,7.,1.,9.],
                         [-.003,3.,2.,2.],[-.004,9.,0.,6.]])

    def test_contact_medians(self):
        expected={'median':(-.0025,0.,0.,0.),'heave':(-.0025,0.,0.,4.5),
                  'moving':(-.0025,5.,1.5,4.5)}
        expected.update({f'single{k}':(z,0.,0.,0.) for k,z in zip((20,40,60,80),self.a[:,0])})
        self.assertEqual(states(self.a),expected)

    def test_contact_invalid(self):
        for a in (self.a[1:],np.full((4,4),np.inf),np.full((4,4),np.nan)):
            with self.assertRaises(ValueError):states(a)

    def test_forward(self):
        q=np.zeros(16);v=np.arange(16,dtype=float)
        np.testing.assert_array_equal(advance(q,v,0),q)
        np.testing.assert_allclose(advance(q,v,4*MS),.004*v)
        self.assertFalse(q.any())

    def test_invalid_feedback(self):
        z=np.zeros(16)
        for args in [(z,z,-1),(z,z,4*MS+1),(z,z[:-1],1),(z,np.full(16,np.nan),0)]:
            with self.assertRaises(ValueError):advance(*args)
