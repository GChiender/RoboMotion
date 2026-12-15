import numpy as np,unittest
from s2r_clock.edge import MS,residual,transitions,walks,quality,eligible

class Timing(unittest.TestCase):
    def test_integer_ns(self):
        t=1_797_070_548_680_009_599
        v=t+np.array([1_500_009,11_500_004,21_499_980],dtype=np.int64)
        np.testing.assert_array_equal(residual(v,t,10),[9,4,-20])
        np.testing.assert_array_equal(residual(v,t,20),[9,-9_999_996,-20])
    def test_heartbeat_overlap(self):
        x=np.zeros((50,16,7))
        x[:,:,6]=(np.arange(50)[:,None]+180)%200
        x[24:,3,2]=.005
        x[37:,::4,0]=.01
        all_changes,axis=transitions(x)
        np.testing.assert_array_equal(np.flatnonzero(all_changes.any(1)),[24,37])
        np.testing.assert_array_equal(np.flatnonzero(axis.any(1)),[37])
        t=np.arange(50)*2*MS
        self.assertEqual(quality(t,x[:,:,6])['heartbeat_skips'],0)
        x[15,:,6]+=1
        self.assertEqual(quality(t,x[:,:,6])['heartbeat_skips'],2)
    def test_heartbeat_gap(self):
        t=np.arange(50)*2*MS
        x=np.tile(np.arange(50)[:,None],(1,16))
        t[20:]+=14*MS
        d=quality(t,x)
        self.assertEqual(d['heartbeat_skips'],0)
        self.assertEqual(d['board_gaps'],1)
    def test_multiaxis(self):
        raw=np.zeros((80,16,7))
        raw[20:,:,1]=1
        raw[30:,:,1]=.9
        raw[55:,3,1]=.4
        f,_=transitions(raw)
        baseline,single=eligible(np.arange(80)*2*MS,f)
        self.assertTrue(baseline[20].all())
        self.assertFalse(single[20].any())
        self.assertFalse(baseline[30].any())
        self.assertTrue(single[55,3])
    def test_mode(self):
        u=np.zeros((50,16,7));u[:,3::4,4]=5;u[20:30,3::4,4]=3
        self.assertEqual(walks(u),[(20,30)])
        u[22,3,4]=5
        with self.assertRaises(ValueError):walks(u)
