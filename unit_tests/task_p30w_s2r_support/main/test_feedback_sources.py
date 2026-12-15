import unittest
import numpy as np
from s2r_support.feedback import previous,combine,select,pairs,BASE,FIELDS
class Feedback(unittest.TestCase):
    def test_f1_tie(self):
        a=np.array([1,3,5,7],dtype=np.int64)+1797070548480003265
        self.assertEqual(previous(a,a[-1]),2)
        self.assertEqual(previous(a,a[-1],1),1)
    def test_f2_reserved(self):
        self.assertEqual(previous(np.array([1,3,5,7]),8,reserve=2),2)
    def test_f3_gap(self):
        for a,k in [([2,4],1),([2,4],10),([1,2,9,10],10)]:
            with self.assertRaises(ValueError):previous(np.array(a),k,1,limit=4)
    def test_f4_clock(self):
        for arr in [[1,2,2],[1,3,2],[1.,3.,4.]]:
            with self.assertRaises(ValueError):previous(np.array(arr),6)
    def test_f5_split(self):
        a,b=[tuple(np.full(n,k) for n in (3,3,16,16,(16,6))) for k in [0.,1.]]
        for m in range(64):
            w,g,q,v,prior=combine(m,a,b)
            for x,i in ((w,0),(g,1),(q[:12],2),(v[:12],3),(q[12:],4),(v[12:],4)):
                self.assertTrue(np.all(x==bool(m&(1<<i))))
            self.assertEqual(prior is not None,bool(m&32))
            if prior is not None:np.testing.assert_array_equal(prior,b[-1])
        with self.assertRaises(ValueError):combine(64,a,b)
    def test_f6_ownership(self):
        a=tuple(np.zeros(n) for n in (3,3,16,16,(16,6)))
        out=combine(63,a,a)
        for value in out:value.fill(2)
        self.assertTrue(all(not x.any() for x in a))
    def test_f7_score(self):
        rows=[(BASE,[1]*5,1.),((3,10),[.8]*5,15.1),((4,13),[.92]*5,1.)]
        self.assertEqual(select(rows),(4,13))
        self.assertEqual(select([rows[0],rows[1]]),BASE)
        self.assertEqual(select([rows[0],((4,13),[1]*5,1.)]),BASE)
        with self.assertRaises(ValueError):select([rows[0],((4,10),[.99]*5,1.)])
    def test_f8_pairs(self):
        for i in range(6):
            self.assertEqual(len(pairs(i)),32)
            self.assertEqual({n for p in pairs(i) for n in p},set(range(64)))
            self.assertTrue(all(a^(1<<i)==b for a,b in pairs(i)))
