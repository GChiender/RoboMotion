import unittest
import numpy as np
from s2r_impulse.echo import detect,readout
MS=1_000_000

class Cases(unittest.TestCase):
    def setUp(self):
        self.start=1797045148618700674
        self.t=self.start+np.arange(-9,12,2,dtype=np.int64)*MS
        self.values=np.zeros(len(self.t))
        self.values[7:]=1.
    def run_edge(self):
        return detect(self.t,self.values,self.start)
    def test_forward(self):
        self.assertEqual(self.run_edge(),('seen',3000000,5000000,7000000,True,True))
    def test_reverse(self):
        vel=np.arange(len(self.t),dtype=float)/10
        expected=3.-1.5*self.values
        effort=.48*(expected-3.*vel)
        normal=readout(vel,effort,.48,3.,1.5)
        self.assertEqual(detect(self.t,normal,self.start),self.run_edge())
    def test_threshold(self):
        self.values[7:]=.5
        self.assertEqual(self.run_edge(),('seen',3000000,5000000,7000000,True,False))
    def test_missing_at_end(self):
        self.values[7:9]=0
        self.assertEqual(self.run_edge(),('missing',None,None,None,True,False))
    def test_preactive(self):
        self.values[4]=.9
        self.assertEqual(self.run_edge(),('preactive',None,None,None,False,False))
    def test_unclean(self):
        self.values[3]=.3
        self.assertEqual(self.run_edge(),('seen',3000000,5000000,7000000,False,False))
    def test_precise_epoch(self):
        self.t[7]+=14
        self.assertEqual(self.run_edge()[2],5_000_014)
    def test_bad_timestamps(self):
        for x in [np.roll(self.t,1),self.t.astype(float),self.t+(self.t>=self.start)*3*MS,self.t[:7]]:
            with self.assertRaises(ValueError):detect(x,self.values[:len(x)],self.start)
    def test_no_step(self):
        with self.assertRaises(ValueError):readout(self.values,self.values,1.,1.,1.)
    def test_bad_source(self):
        self.values[3]=np.nan
        with self.assertRaises(ValueError):self.run_edge()
