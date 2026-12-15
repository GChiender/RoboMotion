import unittest
import numpy as np
import manual_strafe_audit as m


class TestManualStrafe(unittest.TestCase):
    def test_m1_signed_union(self):
        v=np.array([[1,1,1],[0,-1,0],[0,.3,1],[1,0,0],[0,0,0],[0,-.01,0.]])
        o=m.counts(v,1)
        self.assertTrue('concurrent' in o)
        self.assertEqual((o['dominant'],o['reverse'],o['y_nonzero']),(2,2,4))
        self.assertEqual((o['y_with_x'],o['y_with_yaw'],o['concurrent'],o['extra']),(1,2,2,1))
        self.assertEqual(m.counts(v[:1],-1)['reverse'],1)
        self.assertRaises(ValueError,m.counts,v*np.nan,1)

    def test_m2_gap(self):
        board=np.array([1,5,10,14])*m.MS
        host=np.array([1,21,21,42])*m.MS
        np.testing.assert_array_equal(m.delays(board,host,4,20),[False,True,True])
        self.assertRaises(ValueError,m.delays,np.ones(4),host,4,20)

    def test_m2_match(self):
        t=np.array([0,9,10,14,15,17])*m.MS
        mt=np.array([9,10,17])*m.MS
        np.testing.assert_array_equal(m.match(t,mt,np.array([0,1,-1])),[-2,0,1,1,-2,-1])

    def test_m2_signature(self):
        x=np.zeros((16,6));x[:,3:]=[80.,9.,110.]
        x[3::4,3:]=[0.,3.,60.]
        self.assertEqual(m.mode(x),1)
        x[:,5]=150.;x[3::4,4:]=[5.,60.]
        self.assertEqual(m.mode(x),0)
        x[0,5]=300.
        self.assertEqual(m.mode(x),-1)

    def test_m3_constant(self):
        t=np.arange(0,551,50)*m.MS
        v=np.zeros((len(t),3));v[:-1,1]=.57
        mt=np.arange(0,552,2)*m.MS
        flags=np.ones(len(mt),dtype=int)
        good=np.ones(len(mt)-1,dtype=bool)
        h=m.holds(t,v,mt,flags,good)
        self.assertEqual(len(h),1)
        self.assertEqual(h[0]['tail_mode'],'walk')
        good[-2]=False
        self.assertEqual(m.holds(t,v,mt,flags,good)[0]['tail_mode'],'unverified')
        v[5,0]=.001
        self.assertEqual(len(m.holds(t,v,mt,flags,good)),0)

    def test_m2_hold_across_switch(self):
        t=np.array([5,45,80])*m.MS
        mt=np.array([4,20,24,45,89,190])*m.MS
        mask=m.held_during_walk(t,mt,np.array([1,1,1,0,0,1]))
        np.testing.assert_array_equal(mask,[True,False,False])
