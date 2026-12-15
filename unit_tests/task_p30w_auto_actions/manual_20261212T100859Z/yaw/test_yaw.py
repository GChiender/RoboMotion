import unittest
import numpy as np
import yaw

class Tests(unittest.TestCase):
    def test_runs(self):
        a=np.arange(151)*32_000_000
        z=np.zeros(len(a))
        z[15:30]=1
        z[50:76]=1
        z[75:78]=0
        z[78:80]=1
        z[80:88]=-1
        self.assertEqual(yaw.runs(a,z),[(15,29),(50,79),(80,87)])

    def example(self, gap=False):
        t=np.arange(0,24000,5,dtype=np.int64)*1_000_000+10**18
        g=np.zeros(len(t))
        g[400:4400]=-6*np.pi/20
        y=np.angle(np.exp(1j*np.cumsum(g)*.005))
        if gap: t[1300:]+=16_000_000
        a=10**18+np.arange(0,24000,32,dtype=np.int64)*1_000_000
        z=np.zeros(len(a))
        z[60:685]=-1
        x=np.zeros(len(z)); x[61]=.03
        return yaw.analyse(10**12,t-10**18+10**12,t,y,g,a-10**18+10**12,a,x,x*0,z)['turns'][0]

    def test_wrap(self):
        r=self.example()
        self.assertAlmostEqual(r['measured_deg'],-1080)
        self.assertAlmostEqual(r['signed_turns'],-3)
        self.assertEqual(r['x_nonzero'],1)
    def test_gap(self):
        r=self.example(True)
        self.assertIsNone(r['measured_deg'])
        self.assertIn('imu_gap',r['issues'])
