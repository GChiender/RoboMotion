import unittest
from s2r_passage.aim import adjust

class Terminal(unittest.TestCase):
    def test_approach(self):
        self.assertEqual(adjust('cap',[.15,.02,.07],.09,.02,True),[.10,.02,.07])
    def test_symmetry(self):
        self.assertAlmostEqual(adjust('yaw',[.15,0,.6],.11,.021,True)[2],.65)
        self.assertAlmostEqual(adjust('yaw',[.15,0,-.05],.11,-.021,True)[2],-.17)
        self.assertAlmostEqual(adjust('mix',[.15,0,.05],.15,.0165,True)[2],.08)
    def test_scope(self):
        for m in ('cap','yaw','mix'):
            for u in ([0.,0.,0.],[0.,0.,.55],[-.1,.01,.04]):
                self.assertEqual(adjust(m,u,.1,.022,True),u)
            u=[.15,.02,.07]
            for d,b,x in ((.18,.02,True),(.1,.014,True),(.1,.02,False),(0.,.02,True)):
                self.assertEqual(adjust(m,u,d,b,x),u)
            self.assertEqual(adjust(m,[.05,0.,0.],.11,.02,True)[0],.05)
    def test_invalid(self):
        for m,d in [('wrong',.1),('mix',float('nan'))]:
            self.assertRaises(ValueError,adjust,m,[.15,0,0],d,.02,True)
