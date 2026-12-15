import unittest
import numpy as np
from s2r_firstdiv.red_audit import decide, classification, stress

class Independent(unittest.TestCase):
    def test_adjacent(self):
        x=np.zeros((3,3,2,360),bool)
        ts=np.tile(np.arange(3)[:,None]*100,(1,3))
        x[1,0,1,0]=True
        x[1,1,1,-1]=True
        x[2,2,0,0]=True
        self.assertEqual(decide(ts,x),('occupied',140))
        ts[1,2]=0
        self.assertEqual(decide(ts,x),('stale',140))
        ts[1,2]=100
        x[1,1,1,-1]=False
        self.assertEqual(decide(ts,x),('uncertain',240))
        x[2,2,0,0]=False
        self.assertEqual(decide(ts,x),('clear',-1))
        x[1,0,0,0]=True
        with self.assertRaises(ValueError):decide(ts,x)

    def test_substitution(self):
        low=np.zeros((2,360),bool)
        low[1,:4]=True
        empty=np.zeros_like(low)
        rows=stress('S01',low,empty)
        by={r['condition']:r for r in rows}
        self.assertEqual(by['silent_common']['release'],1)
        self.assertEqual(by['silent_a']['detected'],1)
        self.assertEqual(by['lost_common']['uncertain'],1)
        for r in rows:self.assertEqual(r['n'],r['release']+r['uncertain']+r['detected'])
        self.assertEqual(classification(low[None],empty[None])[0],1)
