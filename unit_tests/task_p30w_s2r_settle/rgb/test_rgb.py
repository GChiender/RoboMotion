import unittest
from contextlib import closing
from patrol30.dispatch import Dispatch
from s2r_settle.rgb_gate import Evidence,signal,probe
from s2r_jointloop import sight

class Adapter(unittest.TestCase):
    def test_clear_without_range(self):
        self.assertFalse(probe(signal(Evidence(),None))['permit'])
    def test_false_is_not_clearance(self):
        self.assertFalse(probe(signal(Evidence(),False))['permit'])
    def test_running_loses_range(self):
        v=probe(signal(Evidence(),None),running=True)
        self.assertIn('STOP',v['effects'])
        self.assertFalse(v['permit'])
    def test_nonboolean(self):
        with self.assertRaises(ValueError):signal(Evidence(),1)
    def test_synthetic_positive(self):
        self.assertTrue(probe(signal(Evidence(),True))['permit'])
    def test_unknown_image(self):
        self.assertFalse(probe(signal(Evidence(unknown=True),True))['permit'])
    def test_person(self):
        self.assertFalse(probe(signal(Evidence(person=True),True))['permit'])
    def test_conflict(self):
        self.assertFalse(probe(signal(Evidence(alarm=True),True))['permit'])
    def test_fault(self):
        v=probe(signal(Evidence(valid=False),True))
        self.assertFalse(v['permit'])
        self.assertEqual(v['status'],'REVIEW')
    def test_activation_not_range_gate(self):
        self.assertTrue(probe(signal(Evidence(),None,strict=False))['permit'])
    def test_after_hold(self):
        with closing(Dispatch('check',':memory:')) as d:
            d.tick(0,True,clearance_confirmed=True)
            self.assertFalse(d.tick(200,True,person=True)['permit'])
            for t in range(400,3000,200):
                self.assertFalse(d.tick(t,True,**signal(Evidence(),None,strict=False))['permit'])
    def test_synthetic_colors(self):
        pose=(0.,0.,0.)
        for obj,dark,k in [(None,False,0),((1.,0.),False,1),(None,True,2)]:
            self.assertEqual(sight.interpret(sight.image(pose,obj,0,dark)),k)

class Timed(unittest.TestCase):
    def setUp(self):
        self.r=dict(ready_ns=1000000000,age_ns=230000000,conversion_ns=0,strict_links=True,invalid=[],
                    views=[dict(camera='video0',alarm=False,near=0,uncertain=0),
                           dict(camera='video2',alarm=False,near=0,uncertain=0)])
    def evidence(self,now=1000000000):
        from s2r_settle.rgb_gate import snapshot
        return snapshot(self.r,now)
    def test_exact(self):self.assertTrue(self.evidence().valid)
    def test_one_ns_late(self):self.assertFalse(self.evidence(1000000001).valid)
    def test_future(self):self.assertFalse(self.evidence(999999999).valid)
    def test_conversion(self):
        self.r['conversion_ns']=1
        self.assertFalse(self.evidence().valid)
    def test_gap(self):
        self.r['invalid']=['age']
        self.assertFalse(self.evidence().valid)
    def test_no_telemetry(self):
        self.r['strict_links']=False
        self.assertFalse(self.evidence().valid)
    def test_missing_camera(self):
        self.r['views'].pop()
        self.assertFalse(self.evidence().valid)
    def test_dupe_camera(self):
        self.r['views'][1]['camera']='video0'
        self.assertFalse(self.evidence().valid)
    def test_unknown_person(self):
        self.r['views'][1]['uncertain']=1
        self.assertTrue(self.evidence().person)
    def test_alarm_not_expired_silently(self):
        self.r['views'][0]['alarm']=True
        x=self.evidence(1400000000)
        self.assertFalse(x.valid)
        self.assertTrue(x.alarm)
