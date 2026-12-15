import unittest
from collections import defaultdict
import numpy as np
from s2r_hipphase.gait_run import diagnosis,cycles,modes

class Diagnostic(unittest.TestCase):
    def setUp(self):
        self.t=np.arange(0,2200,5)
        y=np.zeros((len(self.t),4))
        self.graph={'q':(y,modes(y+[.2,-.2,.2,-.2])),'u':(y,y),'w':(y[:,:3],y[:,:3])}
        self.p=[(0,10),(500,560),(1000,1110),(1500,1660)]
    def test_physical_rmse(self):
        rows=[]
        diagnosis(rows,{},self.t,self.graph,'qdiag',self.p)
        self.assertAlmostEqual(rows[0]['raw_rmse'],.2)
        self.assertAlmostEqual(rows[0]['initial_rmse'],.2)
        self.assertAlmostEqual(rows[0]['posthoc_rmse'],.2)
    def test_no_self_score(self):
        rows=[]
        diagnosis(rows,{},self.t,self.graph,'ufront',self.p)
        self.assertEqual({r['signal'] for r in rows},{'q','w'})
    def test_simulated_irregular_periods(self):
        t=self.t
        self.graph['q']=(modes(np.outer(t,[1]*4)),modes(np.outer((t-10)/1.1,[1]*4)))
        rows=[]
        diagnosis(rows,{},t,self.graph,'qdiag',self.p)
        self.assertLess(rows[0]['posthoc_rmse'],1e-10)
        self.assertGreater(rows[0]['initial_rmse'],50)
    def test_signal_weak(self):
        table=defaultdict(list)
        self.assertFalse(cycles(table,{},self.graph))
        self.assertEqual(len(table['灵敏度']),36)
        self.assertEqual(len(table['逐周期']),0)
    def test_support(self):
        rows=[]
        diagnosis(rows,{},self.t,self.graph,'qdiag',self.p)
        self.assertEqual({r['n'] for r in rows},{301})
