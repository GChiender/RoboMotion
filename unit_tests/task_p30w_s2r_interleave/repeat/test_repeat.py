import unittest
from s2r_interleave.repeat import first_cycle
M=1_000_000

def cycle(s):
    return first_cycle(list(range(len(s))),[i*34*M for i in range(len(s))],s)

class Repeat(unittest.TestCase):
    def test_six(self):
        self.assertEqual(cycle('aaaaaa'),5)
    def test_none(self):
        self.assertIsNone(cycle('aaaaa'))
        self.assertIsNone(cycle('abcdefghij'))
    def test_short(self):
        self.assertEqual(cycle('abcabc'),5)
        self.assertEqual(cycle('ababab'),5)
    def test_long(self):
        self.assertEqual(cycle('abcdefgabc'),9)
        self.assertEqual(cycle('abcdefghabc'),10)
        self.assertIsNone(cycle('abcdefghiabc'))
    def test_gap(self):
        self.assertIsNone(first_cycle([0,1,3,4,5,6],[i*M for i in range(6)],'zzzzzz'))
        self.assertEqual(first_cycle([0,1,3,4,5,6,7,8],[i*M for i in range(8)],'zzzzzzzz'),7)
    def test_clock(self):
        for dt in [0,150*M,-1]:
            stamps=[0,1,2,3,4,4+dt]
            self.assertIsNone(first_cycle(list(range(6)),stamps,'aaaaaa'))
        self.assertEqual(first_cycle(list(range(6)),[0,1,2,3,4,4+150*M-1],'aaaaaa'),5)
    def test_misaligned(self):
        with self.assertRaises(ValueError):first_cycle([1],[1,2],['a'])

from s2r_interleave.repeat import capture,raw_change
from s2r_unified.guard import Evidence
import numpy as np
class Capture(unittest.TestCase):
    def feed(self,pattern,rate=0,armed=True):
        history=[]
        obj=Evidence()
        r=[]
        for i,token in enumerate(pattern):
            r.append(capture(obj,history,i,100*i,i*rate,0.,0.,(i,token),armed))
        return r
    def test_eight(self):
        self.assertEqual(self.feed('abcdefghabc')[-1][3:5],(8,2))
    def test_static(self):
        self.assertEqual(self.feed('aaaaaa')[-1],(2,0,0,1,2,1))
        self.assertEqual(self.feed('aaaaaa',armed=False)[-1],(2,0,0,1,0,1))
    def test_moving(self):
        self.assertEqual(self.feed('aaa',.001)[-1][:5],(2,0,0,0,0))
        self.assertEqual(self.feed('aaa',.0011)[-1][:5],(2,1,0,0,2))
    def test_both(self):
        obj=Evidence();history=[]
        for i in range(6):v=capture(obj,history,i,34*i,0.,0.,0.,(b'x',b'y'),True)
        self.assertEqual(v,(3,0,1,1,3,1))
    def test_freeze_versus_rounding(self):
        signal=np.array([135.1,135.2,135.2,135.4,135.15,135.1])
        self.assertEqual(raw_change(signal),4)
        self.assertEqual(raw_change(np.round(signal)),0)
        self.assertEqual(raw_change(np.array([.499,.501]).round()),1)

from s2r_interleave.repeat import flat_residual
class Flat(unittest.TestCase):
    def test_split(self):
        a=np.zeros((8,16),dtype=np.uint8)
        a[:,8::2]=100
        b=a+1
        b[:,8:]+=100
        self.assertEqual(flat_residual(a,b),1.)
    def test_without_flat(self):
        a=np.zeros((8,8),dtype=np.uint8)
        a[:,::2]=200
        self.assertIsNone(flat_residual(a,a))
    def test_unsigned(self):
        a=np.full((8,8),100,dtype=np.uint8)
        self.assertEqual(flat_residual(a,a-1),1.)
