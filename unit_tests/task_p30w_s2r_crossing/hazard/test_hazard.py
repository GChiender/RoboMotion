import unittest
import numpy as np
from s2r_crossing import hazard

class Horizon(unittest.TestCase):
    def test_H01_ceil_notice_floor_deadline(self):
        self.assertEqual(hazard.budget(4451,4956.5)['missing_ms'],20)
        self.assertEqual(hazard.budget(4460,4960)['missing_ms'],0)


class Replay(unittest.TestCase):
    def test_H01_bad_timestamp(self):
        for notice,entry in ((12,11),(20,499),(-2,530),(1,np.nan)):
            with self.assertRaises(ValueError):
                hazard.budget(notice,entry)

    def test_H02_rotation_ramp(self):
        moving=np.tile([0.,0.,.65],(30,1))
        self.assertEqual(hazard.latest_change(moving,500),180)
        self.assertEqual(hazard.latest_change(moving*0,500),500)

    def test_H02_translation_simultaneous(self):
        moving=np.tile([-.08,.01,.04],(30,1))
        self.assertEqual(hazard.latest_change(moving,500),440)

    def test_H02_bad_trace(self):
        for cmd in (np.ones((9,3)),np.full((26,3),np.inf),np.ones((26,2))):
            with self.assertRaises(ValueError):
                hazard.latest_change(cmd,500)

    def test_H03_overlap(self):
        self.assertEqual(hazard.occupied([1,0,1],19.5,42),2.5)
        self.assertEqual(hazard.occupied([1,0,1],20,40),0)

    def test_H03_stable(self):
        active=np.zeros(50,bool)
        active[3]=True
        self.assertEqual(hazard.quiet_at(active,29),80)
        active[28]=True
        self.assertEqual(hazard.quiet_at(active,29),580)
        with self.assertRaises(ValueError):hazard.quiet_at(active,51)

class Physical(unittest.TestCase):
    def test_H04_body_peak_includes_partial_tick(self):
        from s2r_crossing.hazard_replay import stages,crossing
        a=np.zeros(40,bool)
        peak=np.full(40,.01)
        spin=np.full(40,.05)
        case=dict(upstream=a,graph=a,enabled=a,cmd=np.zeros((40,3)),peak=peak,spin=spin)
        ref=dict(event=1,start=520.5,end=540,overlap=0,still=1)
        def check():
            ticks=[dict(t=i*20,inside_ms=19.5 if i==26 else 0,upstream=0,graph=0,
                        enabled=0,cmd=0,peak=x,spin=y) for i,(x,y) in enumerate(zip(peak,spin))]
            exposure=np.zeros(40)
            exposure[26]=19.5
            return crossing({},1,520.5,540,stages(case,ticks,exposure),ref)
        self.assertEqual(check()['all500'],1)
        spin[26]=.051
        ref['still']=0
        self.assertEqual(check()['body_ms'],19.5)
        self.assertEqual(check()['all500'],0)
