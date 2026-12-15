from dataclasses import replace
import numpy as np
import unittest
from s2r_wheelphase.vision_guard import Watch
from s2r_wheelphase.vision_sim import Stream,run_branch

class Replay(unittest.TestCase):
    def setUp(self):
        self.source=Stream('site',np.full((1,128),3600,np.int16),np.full((1,128),2600,np.int16))
        self.guard=Watch('site',1000,0,self.source.mask)
    def run_case(self,name):
        return run_branch(self.guard,self.source,name,1000,True,0)
    def test_first_stop(self):
        for case in ['moving','blind','occlusion','close','loss','outage','replica','map_reopen','lost_pose']:
            r,t=self.run_case(case)
            self.assertEqual(r['stop_ms'],1020,case)
    def test_missed(self):
        for name in ['joint_miss','blink','between']:
            r,_=self.run_case(name)
            self.assertEqual(r['stop_ms'],-1)
    def test_latch(self):
        for case in ['loss','occlusion','pulse','lying_after','lost_pose']:
            r,t=self.run_case(case)
            self.assertEqual(r['would_resume_ms'],1040)
            self.assertEqual(r['restarts'],0)
            self.assertTrue(all(x['action']=='hold' for x in t[1:]))
    def test_reopen(self):
        r,t=self.run_case('map_reopen')
        self.assertEqual(r['stop_ms'],1020)
        self.assertEqual(r['would_resume_ms'],-1)
    def test_unaffected_prior(self):
        r,t=self.run_case('moving')
        self.assertEqual((self.guard.now,self.guard.first_ms),(1000,-1))
    def test_fresh_noise(self):
        a=self.source.sample('moving',1000,1000)[0]
        b=self.source.sample('moving',1020,1000)[0]
        self.assertFalse(np.array_equal(a.pixels,b.pixels))
    def test_repeatable(self):
        self.assertEqual(self.run_case('moving'),self.run_case('moving'))
    def test_recover_base_from_dithered_reference(self):
        class Probe:
            scope='site'
            mask=np.ones((2,16),bool)
            images=dict(free=[np.full((2,16),3595,np.uint16)],narrow=[np.full((2,16),3605,np.uint16)],
                        block=[np.array([[2603]*16,[3597]*16],np.uint16)])
        s=Stream.station(Probe())
        self.assertTrue((s.free==3600).all())
        self.assertEqual(int(np.sum(s.occupied==2600)),16)
    def test_scan_phase(self):
        from s2r_wheelphase.vision_sim import phase_sweep
        rows=phase_sweep(self.guard,self.source,'a',1000)
        self.assertEqual(len(rows),20)
        self.assertEqual(sorted(r['latency_ms'] for r in rows),list(range(20,40)))
        self.assertEqual(self.guard.now,1000)
    def test_hidden_pulse(self):
        from s2r_wheelphase.vision_sim import visible
        self.assertFalse(visible('blink',1000,1001))
        self.assertTrue(visible('blink',1010,1001))
        self.assertFalse(visible('blink',1020,1001))
    def test_full_obstruction_after_solid_appears(self):
        from s2r_wheelphase.vision_sim import PERSIST
        image,_=self.source.sample('occlusion',1000,1000)
        self.assertTrue(np.all(image.pixels==0))
        self.assertIn('occlusion',PERSIST)
