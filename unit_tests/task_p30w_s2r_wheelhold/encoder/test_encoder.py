import unittest
import numpy as np
from s2r_wheelhold import encoder_math as e

class TestEncoder(unittest.TestCase):
    def test_stuck(self):
        self.assertFalse(e.position_usable(np.full(100,12.5)))
        self.assertFalse(e.position_usable(np.full(100,2.0)))
        self.assertTrue(e.position_usable(np.arange(10)/100.))

    def test_average(self):
        x=np.array([[1.],[2.],[3.],[6.],[6.]])
        np.testing.assert_allclose(e.average(x,3)[:,0],[np.nan,np.nan,2.,11/3.,5.])
        np.testing.assert_array_equal(e.average(x,1),x)
        x[-1]=49
        self.assertEqual(e.average(x,3)[3,0],11/3.)
        with self.assertRaises(ValueError):e.average(x,0)

    def test_edge(self):
        t=np.arange(-32,12,2)*e.MS
        x=np.zeros((len(t),4))
        x[t>=2*e.MS,1]=.049
        self.assertEqual(e.bracket(t,x,0,t[-1])['status'],'no_crossing')
        self.assertEqual(e.bracket(t,x,0,t[-1],.002)['status'],'observed')
        self.assertEqual(e.bracket(t,x,0,6*e.MS,.002)['status'],'unconfirmed')
        with self.assertRaises(ValueError):e.bracket(t[::-1],x,0,6*e.MS)
        x[3,0]=np.nan
        with self.assertRaises(ValueError):e.bracket(t,x,0,t[-1])

    def test_relative_shift(self):
        t=np.arange(130)*2*e.MS
        v=np.sin(np.arange(130)/10)
        q=np.r_[0.,np.cumsum((v[:-1]+v[1:])*.001)]
        z=e.angular_windows(t,q,np.roll(v,2),[-2,-1,0,1,2])
        self.assertEqual(set(z),{-2,-1,0,1,2})
        self.assertLess(z[2][1],1e-10)
        self.assertGreater(z[0][1],.01)
        self.assertEqual(z[0][0],116)
        q[:]=12.5
        self.assertEqual(e.angular_windows(t,q,v,[0]),{})

    def test_effort_timing(self):
        t=np.arange(21)*2*e.MS
        target=np.zeros((len(t),4,5))
        target[5:,:,1]=1.
        target[:,:,4]=3.
        target[:,:,2]=.375
        ids=np.array([6,7,8])
        v=np.zeros((len(t),4))
        v[8:,0]=.25
        z=e.effort_input(t,t,target,v,ids,5,1)
        np.testing.assert_allclose(z[:,0],[.375,-.375,2.625])
        with self.assertRaises(ValueError):e.effort_input(t,t,target,v,ids,50,0)

    def test_board_gaps(self):
        t=np.arange(-40,12,2)*e.MS
        x=np.zeros((len(t),4));x[t>0,3]=.2
        t[t>0]+=2*e.MS
        self.assertEqual(e.bracket(t,x,0,16*e.MS)['status'],'observed')
        t[t>0]+=1
        self.assertEqual(e.bracket(t,x,0,16*e.MS)['status'],'board_gap')

    def test_idle_peak(self):
        t=np.arange(-42,12,2)*e.MS
        x=np.zeros((len(t),4))
        x[(t<0)&(t>-30*e.MS),2]=-.051
        self.assertEqual(e.bracket(t,x,0,t[-1])['status'],'active_baseline')

    def test_boundary_window(self):
        t=np.arange(20)*2*e.MS
        q=np.arange(20)*.002
        q[11:]=12.49
        z=e.angular_windows(t,q,np.ones(len(t)),[0])
        self.assertEqual(z[0][0],1)
        self.assertLess(z[0][1],1e-10)
