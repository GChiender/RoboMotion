import numpy as np
import unittest
from s2r_legspeed.vel_capture import calibrated,trim,MS
class Cut(unittest.TestCase):
    def setUp(self):
        self.t=np.arange(1010)*2*MS
        self.x=np.zeros((1010,16,8))
        self.m=np.zeros((1010,16,7))
        self.m[200:512,3::4,4]=3
    def sample(self):
        return trim(self.t,self.x,self.t,self.m,self.t[200],self.t[512])
    def test_signal(self):self.assertEqual(self.sample(),(200,512))
    def test_kd(self):
        self.m[301,3,4]=1.
        with self.assertRaises(ValueError):self.sample()
    def test_start(self):
        self.m[199,3,4]=3.
        with self.assertRaises(ValueError):self.sample()
    def test_leave(self):
        self.m[512,3,4]=3.
        with self.assertRaises(ValueError):self.sample()
    def test_gap(self):
        self.t[400:]+=3000000
        with self.assertRaises(ValueError):self.sample()
    def test_bad(self):
        self.x[300,0,0]=np.nan
        with self.assertRaises(ValueError):self.sample()
    def test_ends(self):
        self.x[512,0,0]=np.nan
        self.assertEqual(self.sample(),(200,512))
class Select(unittest.TestCase):
    def setUp(self):
        self.rows=[dict(clip=k,group=g,mode='board',window=20,selection='clean',status='ok',delay_ms=d,
                        s=1.,unit_ms=d,tau_ms=d) for k,d in [('B01',0.),('B02',1.),('B03',1.),('B04',1.5),('B05',2.)]
                       for g in ('leg','wheel')]
        self.rows[0]['status']='short'
    def test_equal(self):
        self.rows.extend([self.rows[-2]]*150)
        self.assertEqual(calibrated(self.rows)['leg']['delay_ms'],1.25)
    def test_unseen(self):
        self.rows[2]['clip']='C'
        with self.assertRaises(ValueError):calibrated(self.rows)
    def test_dropout(self):
        for v in self.rows:
            if v['group']=='leg':v['status']='short'
        with self.assertRaises(ValueError):calibrated(self.rows)
    def test_unrelated(self):
        self.rows[0]['window']=2
        self.assertEqual(calibrated(self.rows)['leg']['unit_ms'],1.25)
