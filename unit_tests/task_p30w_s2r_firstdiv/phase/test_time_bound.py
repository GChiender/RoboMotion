import itertools,unittest
import numpy as np
from s2r_firstdiv.time_bound import envelope,admissible,residual
T=np.array([0,2,4,6,8])
X=np.array([[0.,4],[2,5],[2,7],[3,6],[0,7]])
Q=np.array([2,3,4,5,6])
class Bound(unittest.TestCase):
    def test_enum(self):
        y=X[T.searchsorted(Q,'right')-1]
        all_offsets=[]
        for d in itertools.product(range(-1,2),repeat=5):
            t=T+d
            if (np.diff(t)>0).all():
                all_offsets.append(abs(X[t.searchsorted(Q,'right')-1]-y))
        np.testing.assert_array_equal(envelope(T,X,Q,1),np.max(all_offsets,axis=0))
    def test_exact(self):
        self.assertFalse(envelope(T,X,Q,0).any())
    def test_negative(self):
        with self.assertRaises(ValueError):envelope(T,X,Q,-1)
    def test_tail(self):
        with self.assertRaises(ValueError):envelope(T,X,Q,3)
    def test_width(self):
        with self.assertRaises(ValueError):envelope(T,X[:-1],Q,2)
    def test_nan(self):
        with self.assertRaises(ValueError):envelope(T,X*np.nan,Q,1)
    def test_trial(self):
        self.assertEqual(admissible(T,X,4,7,np.array([0.,-2.]),2),[(1,1)])
    def test_no_match(self):
        self.assertEqual(admissible(T,X,4,7,np.array([0.,1.]),2),[])
    def test_ties(self):
        self.assertEqual(admissible(T,X*0,4,7,np.zeros(2),2),[(0,2)])
    def test_missed(self):
        with self.assertRaises(ValueError):admissible(T,X,2,4,np.zeros(2),2)
    def test_unknown(self):self.assertIsNone(residual(.3,None))
    def test_small(self):self.assertEqual(residual(.3,.1),0)
    def test_positive(self):self.assertAlmostEqual(residual(.3,.4),.1)

class Overlap(unittest.TestCase):
    def test_islands(self):
        from s2r_firstdiv.time_bound import maximum
        self.assertEqual(maximum([[(0,2),(5,6)],[(2,5)]]),(2,'[2,2]|[5,5]'))
    def test_empty(self):
        from s2r_firstdiv.time_bound import maximum
        self.assertEqual(maximum([[],[]]),(0,''))
    def test_no_rows(self):
        from s2r_firstdiv.time_bound import maximum
        self.assertEqual(maximum([]),(0,''))
