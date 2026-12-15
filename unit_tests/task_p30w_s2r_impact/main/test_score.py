import unittest
import numpy as np
from s2r_impact.score import episodes,check_trace
class Metrics(unittest.TestCase):
    def test_mid_tick(self):
        zone=np.zeros(160,bool);zone[13:100]=True
        events=episodes(zone,[1,0,0,0],[0,1,1,1])
        self.assertEqual(events,[dict(start=6.5,end=50.,overlap=13.5,missed=0)])
    def test_loss(self):
        zone=np.zeros(160,bool);zone[40:80]=True;zone[120:]=True
        events=episodes(zone,[1,1,0,0],[0,0,1,1])
        self.assertEqual([e['missed'] for e in events],[1,0])
        self.assertEqual(sum(e['overlap'] for e in events),20)
    def test_clock(self):
        with self.assertRaises(ValueError):episodes(np.zeros(41,bool),[1],[0])
    def test_clear(self):
        self.assertEqual(episodes(np.zeros(40,bool),[1],[0]),[])
    def test_compare(self):
        q=np.zeros((10401,7))
        a=np.zeros((300,45));a[31,3]=1
        self.assertFalse(check_trace(600,q,a))
        a[31,3]=0
        self.assertTrue(check_trace(600,q,a))
    def test_late_start(self):
        self.assertFalse(check_trace(601,np.zeros((10401,7)),np.zeros((300,45))))
