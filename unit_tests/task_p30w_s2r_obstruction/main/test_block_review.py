from s2r_obstruction.review import check_controls
import numpy as np
from unittest import TestCase
class Proof(TestCase):
    def setUp(self):
        self.e=[dict(ms=0,status='ACCEPTED',stopped=True,active='sid',job='one'),
                dict(ms=200,status='STEP_DONE',stopped=True,active='sid',job='one')]
        self.c=np.zeros((20,8));self.c[:,0]=20*np.arange(20)
        self.c[10:,1]=-1;self.c[:3,2]=[.02,.04,.02];self.c[:2,5]=.04
    def test_grant(self):
        self.assertEqual(check_controls(self.e,self.c),10)
    def test_late(self):
        self.c[12,2]=.01
        with self.assertRaises(ValueError):check_controls(self.e,self.c)
    def test_missing(self):
        self.e[0]['stopped']=False
        with self.assertRaises(ValueError):check_controls(self.e,self.c)
    def test_stale(self):
        self.e[1]['ms']=600
        with self.assertRaises(ValueError):check_controls(self.e,self.c)
    def test_wrong_action(self):
        self.e[1]['active']='sid2'
        with self.assertRaises(ValueError):check_controls(self.e,self.c)
    def test_clock(self):
        self.c[14,0]=280.1
        with self.assertRaises(ValueError):check_controls(self.e,self.c)
