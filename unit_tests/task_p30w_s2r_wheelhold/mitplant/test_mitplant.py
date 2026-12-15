import unittest
import numpy as np
from s2r_wheelhold import mitplant_math as m

MS=10**6
class TapeTests(unittest.TestCase):
    def setUp(self):
        self.tx=np.arange(0,20,2)*MS
        self.u=np.zeros((10,16,6))
        self.u[:,:,5]=30
        self.u[4:,:,0]=1.
        self.lag=np.repeat([4,0],[4,12])*MS
        self.tt=np.arange(4*MS,17*MS,MS//2)
    def test_release(self):
        x=m.raw_hold(self.tt,self.tx,self.u,self.lag)
        np.testing.assert_array_equal(x[:,0,0],self.tt>=12*MS)
        np.testing.assert_array_equal(x[:,4,0],self.tt>=8*MS)
    def test_gap_or_stale(self):
        for tx in (np.delete(self.tx,[4,5]),self.tx[:-3],self.tx[1:],self.tx[::-1]):
            with self.assertRaises(ValueError):
                m.raw_hold(self.tt,tx,self.u[:len(tx)],self.lag)
        self.u[4,1,0]=np.nan
        with self.assertRaises(ValueError):m.raw_hold(self.tt,self.tx,self.u,self.lag)
    def test_group_swap(self):
        sim=np.full((len(self.tt),16,6),-1.)
        for arm in ('legs','wheels','mit','frozen'):
            x=m.swap(self.tt,self.tx,self.u,self.lag,sim,arm,9*MS)
            np.testing.assert_array_equal(x[-1,:,0],np.r_[np.repeat(1 if arm in ('mit','legs') else -1,12),
                np.repeat(1 if arm in ('mit','wheels') else -1,4)])
    def test_shared_prefix_release(self):
        sim=np.full((len(self.tt),16,6),-1.)
        x=m.swap(self.tt,self.tx,self.u,self.lag,sim,'shared',9*MS)
        # first actual packet at 10 ms, held as of delivery rather than retrospective switch
        np.testing.assert_array_equal(x[:,0,0],np.where(self.tt>=14*MS,1,-1))
        np.testing.assert_array_equal(x[:,4,0],np.where(self.tt>=10*MS,1,-1))
    def test_difference(self):
        self.u[:4,:,0]=.25
        self.u[4:,12:,2]=.012
        sim=np.full((len(self.tt),16,6),-1.)
        sim[:,:,0]=.5
        sim[8:,:,0]=2.
        arms=dict(hold=(.5,0),leg_fx=(1.25,0),delta=(1.25,.012),wheel_fx=(.5,.012),jump=(.25,0))
        for arm,(q,ff) in arms.items():
            x=m.probe(self.tt,self.tx,self.u,self.lag,sim,arm,8*MS)
            self.assertEqual(x[-1,0,0],q)
            self.assertEqual(x[-1,12,2],ff)
            np.testing.assert_array_equal(x[:8],sim[:8])
            np.testing.assert_array_equal(x[:16,:4],sim[:16,:4])
    def test_joint_order(self):
        names=[side+'_'+part+'_joint' for side in ('FL','RL','FR','RR') for part in ('hip','thigh','calf','foot')]
        expected=[side+'_'+part+'_joint' for part in ('hip','thigh','calf','foot') for side in ('FL','FR','RL','RR')]
        self.assertEqual([names[i] for i in m.order(names,expected)],expected)
        with self.assertRaises(ValueError):m.order(names,list(reversed(expected)))
    def test_edges(self):
        t=np.arange(-32,20,2)*MS
        y=np.where(t>=4*MS,.06,0)
        v=m.event(t,y,0,9*MS,4)
        self.assertEqual((v['status'],v['hi_ms']),('observed',4))
        self.assertEqual(m.event(t,y,0,8*MS,4)['status'],'unconfirmed')
        self.assertEqual(m.event(t,-y,0,9*MS,4)['status'],'observed')
        y[0:4]=.051
        self.assertEqual(m.event(t,y,0,9*MS,4)['status'],'active_baseline')
    def test_force_bound(self):
        from s2r_wheelhold.mitplant_cross import dry_ok
        self.assertTrue(dry_ok(np.full((2,4),-.75),.75))
        for x in (np.zeros((4,4)),np.ones((3,4)),np.ones((2,3))*.1,np.full((3,4),np.nan)):
            self.assertFalse(dry_ok(x,.75))
    def test_leading(self):
        from s2r_wheelhold.mitplant_cross import lead
        x=[('FL',None),('FR',1),('RL',3),('RR',1)]
        self.assertEqual(lead(1,x),'FR+RR')
        self.assertEqual(lead(None,x),'')
        self.assertEqual(lead(2,x),'mixed')
        self.assertEqual(lead(3,x),'RL')
