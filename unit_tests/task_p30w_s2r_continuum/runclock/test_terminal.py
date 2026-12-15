import unittest
from s2r_continuum.runclock import MS
from s2r_continuum.runclock_owner import ownership
class Owner(unittest.TestCase):
    def test_pending(self):
        self.assertEqual(ownership((9,10,20,30,60,1),50,60),('V702','pending'))
    def test_mixed(self):
        self.assertEqual(ownership((9,50,60,70,80,1),50,60),('','quarantined'))
    def test_processed_not_overwritten(self):
        self.assertEqual(ownership((9,55,57,80,120,1),50,60),('V703','warm'))
        self.assertEqual(ownership((9,60,63,84,121,1),50,60),('V703','active'))
    def test_tail(self):
        self.assertEqual(ownership((9,2,10,15,47*MS,1),50*MS,51*MS),('V702','active'))
