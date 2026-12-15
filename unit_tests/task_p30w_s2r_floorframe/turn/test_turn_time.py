import unittest
import numpy as np
from s2r_floorframe.turn_math import pulse,audit,available,support,MS
class Clocks(unittest.TestCase):
    def setUp(self):
        self.t=2**60+np.arange(50)*2*MS
        self.u=np.zeros((50,3))
        self.u[10:35,2]=-.18
    def test_pulse(self):
        self.assertEqual(pulse(self.t,self.u,-1),(self.t[10],self.t[35]))
    def test_wrong_direction(self):
        with self.assertRaises(ValueError):pulse(self.t,self.u,1)
    def test_overlap(self):
        self.u[12]=0
        with self.assertRaises(ValueError):pulse(self.t,self.u,-1)
    def test_mixed(self):
        self.u[12,0]=.01
        with self.assertRaises(ValueError):pulse(self.t,self.u,-1)
    def test_past_end(self):
        with self.assertRaises(ValueError):pulse(self.t[:34],self.u[:34],-1)
    def test_board(self):
        x=self.t.copy()
        x[20:]+=3*MS
        with self.assertRaises(ValueError):audit(x,self.t,4)
    def test_reversal(self):
        x=self.t.copy()
        x[2]=x[0]
        with self.assertRaises(ValueError):audit(self.t,x,4)
    def test_host(self):
        x=self.t.copy()
        x[1:]+=21*MS
        with self.assertRaises(ValueError):audit(self.t,x,4)
    def test_clock_limit(self):
        d=audit(self.t,self.t,4)
        self.assertTrue(d)
        self.assertEqual(d['board_ms'],2)
    def test_boundary(self):
        with self.assertRaises(ValueError):support(self.t,self.t[0],self.t[-1]+1,4)
    def test_missing_early(self):
        with self.assertRaises(ValueError):support(self.t,self.t[0]-1,self.t[-1],4)
    def test_held(self):
        x=support(self.t,self.t[5]+1,self.t[30]-1,4)
        self.assertTrue(x)
        self.assertEqual((x.start,x.stop),(5,31))
    def test_short_prefix(self):
        with self.assertRaises(ValueError):available(self.t,self.t[0],self.t[-1])
    def test_grid(self):
        t=2**60+np.arange(500)*5*MS
        ix,tail=available(t,t[40]+1,t[300])
        self.assertTrue(ix)
        self.assertEqual(ix,[41,161])
        self.assertEqual(tail,1)
