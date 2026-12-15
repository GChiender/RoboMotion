import unittest
import numpy as np
from s2r_transfer import identify as i

class Mount(unittest.TestCase):
    def test_rotation(self):
        self.assertTrue(callable(i.rotation))
        m=i.rotation(0.,.5)
        np.testing.assert_allclose(m.T@m,np.eye(3),atol=1e-14)
        self.assertGreater(m[0,2],0)
        x=np.zeros((2,42));x[:,3]=1.;x[:,7]=1.
        v=i.to_sensor(x,m)
        self.assertGreater(v[0,5],0)
        self.assertGreater(v[0,9],0)
        np.testing.assert_array_equal(i.to_sensor(x,np.eye(3)),x)
        self.assertEqual(x[0,5],0.)
    def test_worst(self):
        self.assertTrue(callable(i.drift))
        a=dict(left=[dict(shift_deg=-9.)]*4,right=[dict(shift_deg=8.)]*4)
        self.assertEqual(i.drift(a),9.)
        a['left'][3]={'shift_deg':None}
        self.assertIsNone(i.drift(a))
