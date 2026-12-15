import unittest
import numpy as np
from s2r_clock import timing as t
M=10**6


class Timing(unittest.TestCase):
    def test_half(self):
        for rem,phase,even in [(1.5,0,1),(9.85,8.35,1),(11.5,0,0),(19.85,8.35,0)]:
            prev=1797000000000000000
            y=prev+np.arange(-6,0,dtype=np.int64)*20*M+int(rem*M)
            self.assertEqual(t.anchor(y,prev),(int(phase*M),bool(even)))
    def test_cutoff(self):
        before=20*M*np.arange(8)
        with self.assertRaises(ValueError):t.anchor(before,before[-1])
        with self.assertRaises(ValueError):t.anchor(before,before[-1]+21*M)
        with self.assertRaises(ValueError):t.anchor(before[-4:],before[-1]+3*M)
    def test_tolerance(self):
        self.assertEqual(t.anchor(np.array([0,23,43,63,83,103])*M,111500000),(0,False))
        with self.assertRaises(ValueError):t.anchor(np.array([0,20,40,59,79,99])*M,110*M)
    def test_parity(self):
        walk=np.array([0,0,0,1,1,1,0,1,1],bool)
        np.testing.assert_array_equal(t.cycle(walk,False),[0,1,0,1,0,1,1,1,0])
    def test_pair(self):
        s=t.pair(np.array([0,20,40])*M,np.array([2,38,52])*M)
        self.assertEqual((s['paired'],s['miss'],s['extra'],s['mae']),(2,1,1,2.))
    def test_unmatched(self):
        s=t.pair(np.array([0,20])*M,np.array([10,30])*M)
        self.assertEqual((s['paired'],s['miss'],s['extra'],s['mae']),(0,2,2,None))

    def test_stand_ff(self):
        signals=np.zeros((126,16,7))
        signals[:,:,6]=np.arange(len(signals))[:,None]
        signals[:,:,2]=np.arange(len(signals))[:,None]//5
        signals[:,0,0]=np.arange(len(signals))//10
        y=t.observed({'target_board_ns':np.arange(len(signals))*2*M,'target':signals},251*M)
        self.assertEqual(tuple(y),tuple(np.arange(20,250,20)*M))
