import unittest
from s2r_wheelhold import parameters as p
class Order(unittest.TestCase):
 def test_real_frame(self):
    self.assertEqual(p.columns(['FL','RL','FR','RR']),[0,2,1,3])
 def test_bad_frame(self):
    with self.assertRaises(ValueError):p.columns(['FL','FR','RR','RR'])
