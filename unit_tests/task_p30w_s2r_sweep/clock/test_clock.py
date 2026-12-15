import unittest
import numpy as np
from s2r_sweep.clock_math import MS,prefix,jumps,switches,sample

class Clocks(unittest.TestCase):
    def setUp(self):
        self.a=1_790_000_000_000_000_000
        self.t=self.a+np.arange(-2101,500,2)*MS
        self.x=np.zeros((len(self.t),16,7))
        self.x[:,:,6]=(np.arange(len(self.t))%200)[:,None]
        self.x[:,1,0]=((self.t-self.a)//(20*MS))

    def test_prefix_only(self):
        phase,n,mad=prefix(self.t,self.x,self.a)
        self.assertEqual((phase,n,mad),(MS,99,0))
        self.x[self.t>=self.a]=np.nan
        self.assertEqual(prefix(self.t,self.x,self.a),(phase,n,mad))

    def test_counter_not_clock(self):
        self.x[:,1,0]=0
        with self.assertRaises(ValueError):prefix(self.t,self.x,self.a)

    def test_counter_wrap_and_skip(self):
        self.assertEqual(jumps(self.x),0)
        self.assertEqual(jumps(np.delete(self.x,42,0)),1)
        self.x[50,2,6]+=1
        with self.assertRaises(ValueError):jumps(self.x)

    def test_prefix_gap(self):
        with self.assertRaises(ValueError):prefix(np.delete(self.t,90),np.delete(self.x,90,0),self.a)

    def test_four_wheel_edges(self):
        x=self.x[:30]
        x[:,3::4,4]=5
        x[2:22,3::4,4]=3
        start,end=switches(x)
        self.assertEqual((list(start),list(end)),([2],[22]))
        x[22,3,1]=.01
        self.assertFalse(len(switches(x)[1]))

    def test_strict_guard(self):
        t=np.array([0,20,40])*MS
        self.assertEqual(list(sample(t,np.array([21_450_000,21_450_001]),1450)),[0,1])
        with self.assertRaises(ValueError):sample(t,np.array([1]),1450)
        with self.assertRaises(ValueError):sample(t,np.array([100*MS]),1450)
        with self.assertRaises(ValueError):sample(t,np.array([30*MS]),-1)


class Cadence(unittest.TestCase):
    def test_position_even_and_odd(self):
        from s2r_sweep.clock_math import parity
        a=1_790_000_000_000_000_000
        t=a+np.arange(-2001,100,2)*MS
        x=np.zeros((len(t),16,7))
        for offset,expect in [(0,(49,0)),(10,(0,50))]:
            x[:,0,0]=(t-a-offset*MS)//(20*MS)
            self.assertEqual(parity(t,x,a,MS),expect)

    def test_past_cadence_only(self):
        from s2r_sweep.clock_math import track
        a=1_790_000_000_000_000_000
        t=a+np.arange(-2000,510,2)*MS
        t[t>=a+250*MS]-=MS
        q=a+np.arange(0,500,10)*MS
        r=track(t,a,q)
        self.assertEqual(r[-1],q[-1]-MS)
        np.testing.assert_array_equal(q[:26],r[:26])
        np.testing.assert_array_equal(track(t[t<a+497*MS],a,q),r)

    def test_cadence_coverage(self):
        from s2r_sweep.clock_math import track
        with self.assertRaises(ValueError):track(np.arange(12)*MS,0,np.array([10*MS]))


class GuardBounds(unittest.TestCase):
    def test_same_amplitude_packets(self):
        from s2r_sweep.clock_math import equivalent
        t=np.array([0,20,40,60])*MS
        u=np.array([[0],[1],[1],[0]])
        # 40 ms repeats 20 ms command, it is not a new observable edge.
        left,right=equivalent(t,u,np.array([42,61])*MS,1450)
        self.assertEqual((left,right),(MS,22*MS))

    def test_right_endpoint_strict(self):
        from s2r_sweep.clock_math import equivalent
        t=np.array([0,20,40,60])*MS
        u=np.array([[0],[1],[1],[0]])
        self.assertEqual(equivalent(t,u,np.array([22,42,62])*MS,1450),(0,2*MS))
