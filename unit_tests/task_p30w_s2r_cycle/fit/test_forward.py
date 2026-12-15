import unittest
import numpy as np
from s2r_cycle import forward as f

class Response(unittest.TestCase):
    def test_no_future_target(self):
        t=np.arange(200)*2_000_000
        x=np.repeat(np.arange(200)[:,None],16,axis=1).astype(float)
        q=t[101:105]
        self.assertTrue(callable(f.taps))
        a=f.taps(t,x,q,(4,20,100))
        self.assertEqual(a.shape,(4,3,16))
        np.testing.assert_array_equal(a[:,0,0],[99,100,101,102])
        x[103:]=5.
        np.testing.assert_array_equal(a,f.taps(t,x,q,(4,20,100)))
    def test_bad_window(self):
        self.assertTrue(callable(f.taps))
        t=np.arange(200)*2_000_000
        x=np.ones((200,16))
        for ts,query,lags in [(t,t[0:10],(4,20)),(t,t[30:33],(-1,)),(t,t[40:50],(4,3)),
                    (t,t[30:33],(0,4)),(t+np.where(t>=44e6,4_000_000,0),t[23:31],(4,20))]:
            with self.assertRaises(ValueError):f.taps(ts,x,query,lags)
    def test_cross_axis_fit(self):
        self.assertTrue(callable(f.fit))
        x=np.random.default_rng(1616).normal(size=(400,3,16))
        y=2*x[:,0]+np.roll(x[:,2],1,axis=1)+3.
        co=f.fit(x[:300],y[:300],.00001,True)
        np.testing.assert_allclose(f.pred(co,x[300:]),y[300:],atol=.00001)
        own=f.fit(x[:300],y[:300],.00001,False)
        self.assertGreater(np.std(f.pred(own,x[300:])-y[300:]),.7)
