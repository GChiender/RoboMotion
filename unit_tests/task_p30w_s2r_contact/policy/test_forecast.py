import unittest
import numpy as np
from s2r_contact.policy_forecast import Inputs, predict, arrivals, shape
from s2r_contact.policy import prior, MS


class TestForecast(unittest.TestCase):
    def test_before_tick(self):
        observed=np.array([0,20,40])*MS
        labels=np.array([1,21,41])*MS
        np.testing.assert_array_equal(arrivals(observed,labels),[0,1,2])
        with self.assertRaises(ValueError):
            arrivals(observed,np.array([61,63])*MS)

    def test_switch(self):
        angular=np.zeros((6,3))
        up=angular.copy()
        up[:,2]=-1
        q=np.zeros((6,16))
        s=Inputs(angular,up,q,q,np.zeros((6,16,6)))
        walking=np.array([0,1,1,0,0,1],bool)
        v=angular.copy()
        v[walking,2]=1
        pred=predict(s,walking,v)
        d=prior.Driver('zero')
        expected=np.array([d.step(m,w,f,x,x,r) for m,w,f,x,r in zip(walking,angular,up,q,v[:,2])])
        np.testing.assert_array_equal(pred,expected)

    def test_transfer(self):
        a=Inputs(*[np.zeros((2,n)) for n in [3,3,16,16,16]])
        b=Inputs(*[np.ones((2,n)) for n in [3,3,16,16,16]])
        z=a.replace(b,5)
        self.assertEqual(z.q[:,:12].sum(),0)
        self.assertEqual(z.dq[:,12:].sum(),8)
        self.assertEqual(z.omega.sum(),6)
        self.assertEqual(z.previous.sum(),0)
        self.assertEqual(a.dq.sum(),0)

    def test_future_no_change(self):
        u=np.zeros((310,3))
        ticks=np.arange(310)*10*MS
        raw=dict(cmd_board_ns=ticks-3*MS,cmd=u)
        p=shape(raw,ticks,1450,'yaw')
        u[200:,2]=1.
        pred=shape(raw,ticks,1450,'yaw')
        np.testing.assert_array_equal(p[:200],pred[:200])
        self.assertTrue(pred[-1,2]>0.)
