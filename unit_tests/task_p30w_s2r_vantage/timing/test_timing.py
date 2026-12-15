from unittest import TestCase
import numpy as np
from s2r_vantage import timing_check as tc


class Delayed(TestCase):
    def test_older_hit_beats_new_clear(self):
        t=np.array([0,20,40,60,80])
        actual=tc.packets(t,np.array([0,1,1,1,1]))
        self.assertEqual(actual.tolist(),[False,False,False,False,True])

    def test_reject_stale_and_missing_packets(self):
        for t,p in [([0,40],[1,0]),([20,40],[2,1]),([],[]),([0,20],[1])]:
            with self.assertRaises(ValueError):
                tc.packets(np.array(t),np.array(p))

    def test_endpoint_uses_centimetres(self):
        x=np.array([-.404,-.406,1.904,1.906,0,0])
        y=np.array([.844,.84,-.844,-.84,-.846,.5])
        self.assertEqual(tc.inside(x,y).tolist(),[True,False,True,False,False,True])

    def test_advance_both_passes(self):
        t=np.array([-901,-900,-.5,0,1439.5,1440,1639.5,1640,2539.5,2540,3979.5,3980])
        self.assertEqual(tc.passes(t,0,False).tolist(),[0,0,0,1,1,0,0,0,0,2,2,0])
        self.assertEqual(tc.passes(t,0,True).tolist(), [0,1,1,1,1,0,0,2,2,2,2,0])

    def test_partial_interval_and_short_record(self):
        ok=np.ones(26,bool)
        ok[-1]=False
        self.assertTrue(tc.confirmed(500,ok))
        for t in [None,499.5,500.5,520]:
            self.assertFalse(tc.confirmed(t,ok))
        self.assertFalse(tc.confirmed(600,ok[:25]))


class Ticks(TestCase):
    def test_async_permission(self):
        ts=np.array([0,200,220,240,260])
        ev=[dict(ms=t,permit=i==1) for i,t in enumerate([0,200,240])]
        self.assertEqual(tc.authority(ev,ts).tolist(),[False,True,True,False,False])
        for bad in [ev[1:],ev+[ev[-1]],ev+[dict(ms=241,permit=True)]]:
            with self.assertRaises(ValueError):
                tc.authority(bad,ts)

    def test_half_ms_across_tick(self):
        live=np.zeros(80,bool)
        live[37:44]=True
        self.assertEqual(tc.overlap(live,[1,0]).tolist(),[1.5,0])
        self.assertEqual(tc.starts(live),[18.5])
        with self.assertRaises(ValueError):
            tc.overlap(live,[1])

    def test_early_actuator_change(self):
        a=np.zeros((7,16,6))
        b=a.copy()
        b[5,13,4]=1
        self.assertEqual(tc.change(a,b),5)
        self.assertIsNone(tc.change(a,a))

    def test_no_future_signal(self):
        self.assertIsNone(tc.earliest([None,None]))
        self.assertEqual(tc.earliest([None,420,400]),400)
        self.assertEqual(tc.difference(520.5,400),120.5)
        self.assertIsNone(tc.difference(520,None))

    def test_target_wrt_heading(self):
        q=np.zeros((28001,7))
        q[:,3]=q[:,6]=2**-.5
        c=dict(kind='sudden',target=True,side=1,start=4000,at=600,anchor=(0,0,0),distance=.8,lift=-1,shade=-1)
        seg,zone,_,_,gap,f,y,_=tc.positions(q,c,True)
        i=(4600+720)*2
        self.assertAlmostEqual(f[i],0.)
        self.assertAlmostEqual(y[i],-.8)
        self.assertAlmostEqual(gap[i],352.)
        self.assertTrue(zone[i])
        self.assertEqual(np.count_nonzero(seg),9360)
        seg,zone,*_=tc.positions(q,dict(c,kind='empty',target=False),False)
        self.assertFalse(seg.any() or zone.any())

    def test_rear_time_offset(self):
        q=np.zeros((28001,7))
        X,Y,h=np.zeros((3,28001))
        active=np.zeros(28001,bool)
        rgb=np.zeros((282,54,96,3),np.uint8)
        active[192]=True
        X[192]=-1
        self.assertEqual(tc.rear_clock(q,(X,Y,h,active),rgb),(1,1,1))
        active[192]=False
        active[200]=True
        self.assertEqual(tc.rear_clock(q,(X,Y,h,active),rgb),(0,0,0))
