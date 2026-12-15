import unittest
import numpy as np
from s2r_settle.onset import stationary, settle, compare


class Checks(unittest.TestCase):
    def test_stationary(self):
        t=np.arange(-40,10,2,dtype=np.int64)*10**6
        v=np.zeros((len(t),16))
        gyro=np.zeros((len(t),3))
        u=np.zeros((len(t),4))
        v[t>0]=20
        self.assertTrue(stationary(0,0,t,t,v,t,t,gyro,t,t,u))
        v[t==0]=.05
        self.assertFalse(stationary(0,0,t,t,v,t,t,gyro,t,t,u))
        v[t==0]=0
        u[t==-2*10**6]=1
        self.assertFalse(stationary(0,0,t,t,v,t,t,gyro,t,t,u))
        self.assertFalse(stationary(0,0,t,t,v,t,t+10**7,gyro,t,t,u*0))
    def test_force(self):
        self.assertAlmostEqual(settle(lambda x:x*100000.,400.),.004,places=7)
        self.assertEqual(settle(lambda x:0.,400.),0.)
    def test_match(self):
        src={'a':(1.,1),'b':(3.,0),'c':None}
        dst={'a':(2.,0),'b':None,'c':(0.,1)}
        r=compare(src,dst)
        self.assertEqual((r['new'],r['lost'],r['common'],r['before_ok'],r['after_ok']),(1,1,1,1,0))
        self.assertEqual(r['change_ms'],1.)
