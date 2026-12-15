import unittest
import numpy as np
from s2r_earlystop import coast

class Handoff(unittest.TestCase):
    def test_crossing_direction_and_boundary(self):
        for z in (0.,.025,-.025,.0249,-.0249):
            self.assertEqual(coast.choose('split',z),6)
        for z in (.0251,-.0251,2.):
            self.assertEqual(coast.choose('split',z),12)
            self.assertEqual(coast.choose('even',z),6)
        for bad in (float('nan'),float('inf')):
            with self.assertRaises(ValueError):coast.choose('split',bad)
        with self.assertRaises(ValueError):coast.choose('other',0.)

    def test_locked_until_motion(self):
        m=coast.Rule('split')
        self.assertEqual(m.update(False,False,0.,np.zeros(12)).max(),0)
        for k in range(1,14):
            q=m.update(True,True,.04 if k==1 else 0.,np.ones(12))
            np.testing.assert_allclose(q,np.full(12,min(1,k/12)))
        m.update(False,False,.1,np.zeros(12))
        for k in range(1,9):
            q=m.update(True,True,.02 if k==1 else .1,np.ones(12))
            np.testing.assert_allclose(q,np.full(12,min(1,k/6)))

    def test_no_cap_or_low_jump(self):
        for cap,scale in ((True,.19),(False,.21)):
            rule=coast.Rule('split')
            rule.update(False,False,0.,np.zeros(12))
            np.testing.assert_allclose(rule.update(True,cap,0.,np.full(12,scale)),scale)
            np.testing.assert_allclose(rule.update(True,True,0.,np.ones(12)),1.)


class Audit(unittest.TestCase):
    def test_half_open_window_and_tail(self):
        from s2r_earlystop.coast_data import angle_window
        yaw=np.radians(179+np.arange(80)*.1)
        yaw[yaw>np.pi]-=2*np.pi
        self.assertIsNone(angle_window(yaw,0,69))
        r=angle_window(yaw,0,70)
        for key,v in [('d120_deg',.6),('d400_deg',2),('d1400_deg',7),('tail_deg',5)]:
            self.assertAlmostEqual(r[key],v)
        with self.assertRaises(ValueError):angle_window(yaw,0,len(yaw))

    def test_duration_reconstruction(self):
        from s2r_earlystop.coast_data import reconstruct
        n=23
        raw=np.zeros((n,12));raw[1:]=1.;raw[8:]=2.;raw[9:]=3.
        v=np.full(n,.026);v[1]=.02
        off=np.ones(n,dtype=bool);off[[0,8]]=False
        y,pick=reconstruct(raw,v,off,off,'split')
        self.assertAlmostEqual(y[1,0],1/6)
        self.assertAlmostEqual(y[9,0],2+1/12)
        self.assertEqual(pick,{1:6,9:12})
        with self.assertRaises(ValueError):reconstruct(raw,v[1:],off,off,'split')

    def test_common_prefix_stop_has_same_measurement(self):
        from s2r_earlystop import coast_score
        base=dict(zero_ms=100,gz0=-.012,d120_deg=1.,d400_deg=2.,tail_deg=.2,d1400_deg=2.2,selection=12)
        new=dict(base,selection=6,d1400_deg=-2.3)
        with self.assertRaises(ValueError):
            coast_score.common({3:base},{3:dict(new,gz0=.012)},100)
        self.assertAlmostEqual(coast_score.common({3:base},{3:new},100)['delta_d1400_deg'],.1)
