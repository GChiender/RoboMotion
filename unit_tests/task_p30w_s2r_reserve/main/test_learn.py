import unittest
import numpy as np
from s2r_reserve.policy import fit,decide,state

class Learning(unittest.TestCase):
    def test_split(self):
        a=[[1,i] for i in range(8)]
        loss=np.ones((8,5))
        loss[:4,1]=loss[4:,3]=0
        rule=fit(a,loss)
        self.assertEqual([decide(rule,x) for x in a],[.25]*4+[.75]*4)

    def test_rare(self):
        loss=np.ones((8,5))
        loss[:,2]=.3
        loss[0,4]=0
        self.assertEqual(fit([[i,i] for i in range(8)],loss)['field'],-1)
        self.assertEqual(fit([[i,i] for i in range(8)],loss)['left'],.5)

    def test_minimum(self):
        self.assertEqual(fit([[1,1]]*4,np.ones((4,5)))['left'],0)
        self.assertEqual(state([3,-1,4,0],[0,.2,-.6]),(2,.6))
        for invalid in (np.ones((4,2)),np.full((4,5),np.nan)):
            with self.assertRaises(ValueError):fit([[1,1]]*4,invalid)
