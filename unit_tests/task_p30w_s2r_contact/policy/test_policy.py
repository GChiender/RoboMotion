import unittest
import numpy as np
from s2r_contact.policy import Hold, command, stages, score, latest, MS


class TestCausal(unittest.TestCase):
    def test_hold(self):
        h=Hold()
        p=np.array([1.,1.,2.,3.])
        check=np.testing.assert_allclose
        check(h.update(False,p),0.)
        check(h.update(False,p+.2),-.2)
        check(h.update(True,p+1.),0.)
        check(h.update(False,p+2.),0.)
        check(h.update(False,p+2.25),-.25)
        check(Hold(p).update(False,p+1),-1.)
    def test_late(self):
        t=np.arange(5)*10*MS
        y=np.zeros((5,3))
        y[1:,2]=1.
        ticks=t[1:]+1400000
        np.testing.assert_array_equal(command(t,y,ticks,1400),[0,1,1,1])
        np.testing.assert_array_equal(command(t,y,ticks,1399),[1,1,1,1])
        with self.assertRaises(ValueError):
            command(t,y,ticks,-10)
        y[0,1]=.4
        with self.assertRaises(ValueError):
            command(t,y,ticks,1400)
    def test_no_future(self):
        self.assertRaises(ValueError,latest,np.array([3,6]),np.array([1]))
        self.assertRaises(ValueError,latest,np.array([3,3]),np.array([7]))
        self.assertEqual(latest(np.array([3,7,10]),np.array([7]))[0],0)
    def test_stages(self):
        t=np.arange(-1,25)*1000*MS
        edges=np.array([[0,10],[12,22]])*1000*MS
        a=stages(t,edges)
        self.assertEqual(a[0],'warm')
        self.assertEqual(a[1],'L_start')
        self.assertEqual(a[4],'L_early')
        self.assertEqual(a[5],'L_mid')
        self.assertEqual(a[11],'L_release')
        self.assertEqual(a[12],'between')
        self.assertEqual(a[23],'R_release')
        self.assertEqual(a[24],'end')
    def test_active_and_full(self):
        x=np.zeros((3,16,6))
        x[0,12,2]=.032
        x[1,15,1]=-.3
        r=score(x)
        self.assertEqual((r['active_hits'],r['packet_hits']),(2,1))
        x[0,2,2]=np.nan
        self.assertRaises(ValueError,score,x)
