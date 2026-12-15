import unittest
import numpy as np
from s2r_isolation.state import before,correction,rank
class Seed(unittest.TestCase):
    def test_no_lookahead(self):
        a=np.array([12,14,17,21])
        self.assertEqual(before(a,17,1),2)
        self.assertEqual(before(a,19,2),2)
        for t in (10,20):
            with self.assertRaises(ValueError):before(a,t,2)
    def test_kinematic(self):
        j=np.tile(np.eye(3),(4,1,1))
        j[3]*=3
        np.testing.assert_array_equal(correction(j,np.array([1,2,3])),[-1,-2,-3])
        with self.assertRaises(ValueError):correction(j[:2],np.ones(3))
    def test_train_only(self):
        a=[dict(session=s,key=s+str(i),lead=lead,model=m,err=e) for i in range(9) for lead in (0,120) for s in ['C'] for m,e in enumerate([-2,1,3,6])]
        self.assertEqual(rank(a),1)
        with self.assertRaises(ValueError):rank(a+[dict(a[0],session='D')])
        with self.assertRaises(ValueError):rank(a[1:])
