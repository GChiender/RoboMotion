import numpy as np,unittest
from s2r_settle import short as c
class Forecast(unittest.TestCase):
    def test_causal(self):
        t=np.arange(5)*10**7
        u=np.zeros((5,3));u[1,2]=1.5;u[2:]=np.nan
        out=c.hold(t,u,2*10**7,200*10**6)
        self.assertTrue(np.all(out['cmd'][1:,2]==1.5))
        self.assertGreater(out['cmd_board_ns'][-1],2*10**7+200*10**6)
        self.assertEqual(len(out['cmd']),len(out['cmd_board_ns']))
    def test_stale(self):
        with self.assertRaises(Exception):c.hold(np.array([0]),np.zeros((1,3)),101*10**6,0)
    def test_partition(self):
        m=10**6
        bounds=c.windows(np.arange(0,5000,20)*m,110*m,3510*m)
        self.assertEqual(list(bounds),[56,66,76,86,96,106])
    def test_forecast(self):
        s=np.zeros((16,2));s[:,1]=.5
        h,v=c.simple(s)
        self.assertEqual(h.shape,(10,16))
        np.testing.assert_allclose(v[-1,:3],.1)
        np.testing.assert_allclose(v[:,3::4],.5)
        np.testing.assert_allclose(h[:,:3],0.)
