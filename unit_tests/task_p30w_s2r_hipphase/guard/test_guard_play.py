from dataclasses import replace
import unittest
import numpy as np
from s2r_hipphase.guard_play import Probe,overlay
from s2r_hipphase.guard_depth import footprint,project

class Replay(unittest.TestCase):
    def setUp(self):
        size=(5,4)
        self.aux=dict(free=np.stack([project(size,[],i) for i in range(3)]),
                      block=np.stack([project(size,[[2.,.95,2.10,1.05,1.]],i) for i in range(3)]))
        self.probe=Probe('key','a',1000,[(1100,1000,0,'open'),(1200,1100,0,'open'),(1300,1200,0,'open')],
               dict(ms=1600,job='a',cursor=1,stopped=True,status='ACCEPTED',block=False,ok=False),
               footprint(size,[[1.,1.],[3.,1.]]),self.aux)
    def test_visible(self):
        for lag in (560,600):
            r=overlay(self.probe,'report',560,lag)
            self.assertEqual((r['primary'],r['decision']),('hold','hold'))
    def test_late_and_hidden(self):
        for lag in (601,620,None):
            r=overlay(self.probe,'hidden',560,lag)
            self.assertEqual((r['primary'],r['decision']),('go','hold'))
    def test_boundary(self):
        for t,word in [(540,'hold'),(580,'hold'),(581,'go'),(600,'go')]:
            self.assertEqual(overlay(self.probe,'hidden',t,None)['decision'],word)
    def test_same_observation(self):
        a=overlay(self.probe,'normal',None,None)
        b=overlay(self.probe,'joint_miss',560,None)
        self.assertEqual(a['decision'],'go')
        self.assertEqual((a['readings'],a['decision']),(b['readings'],b['decision']))
        self.assertEqual((a['false_go'],b['false_go']),(0,1))
    def test_corrupt(self):
        for case in ('late_frame','loss','occlusion','replay','other_job'):
            self.assertEqual(overlay(self.probe,case,None,None)['decision'],'hold',case)
    def test_rejected_primary(self):
        a=replace(self.probe,received=self.probe.received[:-1])
        self.assertEqual(overlay(a,'normal',None,None)['decision'],'hold')
    def test_archived_acceptance_is_only_an_audit(self):
        p=replace(self.probe,handoff=dict(self.probe.handoff,status='HOLD'))
        r=overlay(p,'normal',None,None)
        self.assertEqual(r['matched'],0)
        self.assertEqual(r['decision'],'go')
    def test_missing_second_frame_under_real_block(self):
        r=overlay(self.probe,'missing_block',560,None)
        self.assertEqual((r['decision'],r['false_go'],r['packets']),('hold',0,2))
    def test_unchanged_control_if_unknown_future_map_report(self):
        a,b=[overlay(self.probe,'hidden',560,t) for t in (None,620)]
        for key in ('primary','decision','readings','reason','map_visible'):
            self.assertEqual(a[key],b[key])
