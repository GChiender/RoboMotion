from unittest import TestCase
from s2r_wheelhold.decision import quality,leader
import numpy as np
class Sensitivity(TestCase):
 def test_below_threshold(self):
    r=quality(np.zeros((2,4)),np.full((2,4),.05))
    self.assertEqual((r['called'],r['active'],r['signal_rmse']),(0,0,None))
 def test_sign(self):
    a=np.array([[.09,.07,-.06,0.]])
    b=np.array([[-.08,.07,0.,.08]])
    r=quality(a,b)
    self.assertEqual((r['hit'],r['signed_hit'],r['misses'],r['false']),(2,1,1,1))
 def test_first_tie(self):
    items=[dict(channel=k,t=str(t)) for k,t in zip(['FL','FR','RL','RR'],[9,2,2,4])]
    self.assertEqual(leader(items,'t'),'FR+RL')
    items[0]['t']=''
    with self.assertRaises(ValueError):leader(items,'t')
 def test_bad_dimensions(self):
    with self.assertRaises(ValueError):quality(np.zeros((2,4)),np.ones((2,3)))
