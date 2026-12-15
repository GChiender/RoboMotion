import unittest
import numpy as np
import checkmap as cp

class Segments(unittest.TestCase):
    def test_exact_box(self):
        a=np.array([[-1.,.3],[-1.,.4],[.5,2.],[3.,3.],[0.,0.],[2.,.5]])
        b=np.array([[2.,.3],[-1.,.4],[2.,.5],[3.,3.],[.1,.1],[1.,.5]])
        d,t=cp.box(a,b,(0.,0.,1.,1.))
        np.testing.assert_allclose(d,[0.,1.,.5/np.sqrt(2),np.sqrt(8.),0.,0.],atol=1e-12)
        self.assertAlmostEqual(t[0],1./3)
        self.assertAlmostEqual(t[2],.5)
    def test_edge(self):
        d,t,k=cp.nearest(np.array([[1.,3.],[1.,-.2]]),dict(size=[4,4],boxes=[]))
        self.assertAlmostEqual(d[0],-.2)
        self.assertEqual(k[0],2)
        self.assertEqual(t[0],1.)
    def test_marker(self):
        # Marker heads from -0.935 to +0.935 along Y. Closest is halfway between samples.
        p=np.tile([0.,.0085],(121,1))
        d,t=cp.marker(p,[0.,0.,0.],100)
        self.assertAlmostEqual(d,1.16)
        self.assertAlmostEqual(t,1210.)
    def test_truth(self):
        p=np.zeros((27,13));p[:,3]=1.
        p[0,7]=1.
        self.assertTrue(cp.reached(p,(.08,0.),0.)['valid'])
        self.assertFalse(cp.reached(p,(.081,0.),0.)['valid'])
        p[-1,7]=.011
        self.assertFalse(cp.reached(p,(.08,0.),0.)['valid'])
    def test_maps(self):
        rooms=cp.maps()
        self.assertEqual(len(rooms),48)
        self.assertEqual(rooms['P01']['start'],[1.4,1.4])
        self.assertEqual(len(rooms['P48']['points']),3)
