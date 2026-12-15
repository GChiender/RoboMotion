import unittest
import numpy as np
from s2r_frontier import loss,pairs
class Checks(unittest.TestCase):
    def readings(self):
        p=np.zeros((51,13));v=np.zeros((50,2))
        p[3,0]=.08;p[4,0]=.080001
        v[24,1]=.051
        return p,v
    def test_strict_over(self):
        r=loss.measures(*self.readings())
        self.assertEqual((r['over80_ms'],r['peak_ms']),(80,80))
    def test_move_late(self):
        p,v=self.readings()
        self.assertEqual(loss.measures(p,v)['stable_ms'],1000)
        v[25,0]=.011
        self.assertIsNone(loss.measures(p,v)['stable_ms'])
    def test_no_final_resumption(self):
        p,v=self.readings()
        v[-1,0]=.011
        self.assertIsNone(loss.measures(p,v)['stable_ms'])
    def test_unusable(self):
        p,v=self.readings()
        with self.assertRaises(ValueError):loss.measures(p[1:],v)
        v[0,0]=np.nan
        with self.assertRaises(ValueError):loss.measures(p,v)
    def test_matrix_coverage(self):
        x=dict(method='base',model='sr9',site='F01')
        self.assertEqual(pairs.select([x],{'F01'},'sr9','base'),{'F01':x})
        for rows in [[],[x,x],[dict(x,model='fit1')]]:
            with self.assertRaises(ValueError):pairs.select(rows,{'F01'},'sr9','base')

from s2r_frontier.arrival import compare
class Arrival(unittest.TestCase):
    def test_at_limit(self):
        self.assertEqual(compare(76.,4.,4.5,.5),(0.,0.))
    def test_excess(self):
        x,y=compare(34.,4.,4.675,.36)
        self.assertGreater(x,0.)
        self.assertAlmostEqual(y,-.035)
    def test_bad_input(self):
        for k in (-1.,np.inf,np.nan):
            with self.assertRaises(ValueError):compare(20.,k,3.,.1)
