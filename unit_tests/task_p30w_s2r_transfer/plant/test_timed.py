import unittest
import numpy as np
from s2r_transfer import timed as t

class PolicyClock(unittest.TestCase):
    def test_sample_state(self):
        self.assertTrue(callable(t.sequence))
        # Timeline from score tick 0 to next score tick 40. Samples are at
        # 3 + 20 - 10, 3 + 20 - 4 and next slot +20, before action at 43.
        seq=t.sequence(4,10,[0,8])
        self.assertEqual([(a,b) for a,b,_,_ in seq if b=='imu'],[(13,'imu'),(33,'imu')])
        self.assertEqual([a for a,b,_,_ in seq if b=='joint'],[19,39])
        self.assertEqual([a for a,b,_,_ in seq if b=='fire'],[3,23])
        self.assertEqual(sum(n for _,k,n,_ in seq if k=='advance'),40)
        self.assertEqual([a for a,k,n,i in seq if k=='advance' and i==8],[11,31])
        with self.assertRaises(ValueError):t.sequence(0,10,[0,8])
        with self.assertRaises(ValueError):t.sequence(4,10,[21])
    def test_old_clock(self):
        self.assertTrue(callable(t.sequence))
        seq=t.sequence(1,7,[0,8])
        self.assertEqual([a for a,k,_,_ in seq if k=='joint'],[2,22])
        self.assertEqual([a for a,k,_,_ in seq if k=='imu'],[16,36])
    def test_first_response(self):
        self.assertTrue(callable(t.peaks))
        x=np.arange(500)*2000000
        y=x+225000
        edges=np.arange(10,480,10)
        vel=np.zeros((500,16))
        vel[edges+3]=1
        values=np.cumsum(vel,axis=0)
        amplitude=np.ones((len(edges),16))
        amplitude[:,0]=0
        p=t.peaks(x[edges],y,amplitude,values)
        self.assertIsNone(p[0])
        self.assertEqual(p[1]['offset'],3)
        self.assertAlmostEqual(p[1]['ms'],6.225)
        with self.assertRaises(ValueError):t.peaks(x[edges],y[::-1],amplitude,values)
