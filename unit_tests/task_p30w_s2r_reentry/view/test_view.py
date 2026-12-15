import unittest
import numpy as np
from s2r_reentry import view


class Replay(unittest.TestCase):
    def test_quiet_handles_last_motion_interval(self):
        self.assertEqual(view.quiet(np.array([1,0,1,0,0], bool),100),60)

    def test_missing_coverage(self):
        with self.assertRaises(ValueError):
            view.quiet(np.array([False]),21)

    def test_actual_entry_and_absence(self):
        q = np.zeros((40001,7))
        q[:,3] = 1
        c = dict(anchor=[0.,0.,0.], distance=1.4, reference=9918, side=1)
        spans, _ = view.intrusion(c,q,True)
        self.assertEqual(len(spans),2)
        self.assertAlmostEqual(spans[0][0],9718,delta=.5)
        q[:,0] = 5.
        self.assertIsNone(view.first(view.intrusion(c,q,False)[0]))

    def test_phase_veto_requires_changed_permission(self):
        events = [dict(ms=0,permit=False,pre_forecast=False),
                  dict(ms=200,permit=False,pre_forecast=True),
                  dict(ms=400,permit=False,pre_forecast=False)]
        self.assertEqual(view.pauses(events,True),([[200,400]],[]))
        with self.assertRaises(ValueError):
            view.pauses(events,False)

    def test_no_incomplete_roster(self):
        with self.assertRaises(ValueError):
            view.roster(dict(stage='matched',device=False,formal={},jobs=[]),[])

    def test_depth_delivery_at_control_tick(self):
        frames = [['S',t,t+80,False,'ok',t==30,'ok',t==30,False] for t in range(-120,20000,50)]
        time = np.array([r[2] for r in frames])
        indices = time.searchsorted(view.T,side='right')
        audit = [[ms,i,'free',frames[i-1][1],None] for ms,i in zip(view.T,indices)]
        links = [[ms,stamp,True,None] for ms,_,_,stamp,_ in audit]
        r = view.depth('S',frames,audit,links)
        self.assertEqual(r['wide'],[[120,160]])
        self.assertEqual(r['near'],[])
        audit[3][1] += 1
        with self.assertRaises(ValueError):
            view.depth('S',frames,audit,links)

    def test_escaped_and_deterministic(self):
        data = {'layout':'</script><script>bad()'}
        text = view.render(data)
        self.assertNotIn(data['layout'],text)
        self.assertEqual(text,view.render(data))
        self.assertIn("connect-src 'none'",text)

    def test_controller_and_sensor_identity(self):
        partial=dict(stage='matched',device=False,formal={})
        jobs=[[mode+str(t),site,k,mode,0,.55,False] for mode in view.MODES for t in view.PHASES
              for site in view.SITES for k in view.KINDS]
        receipts=[dict(episode=r) for r in jobs]
        spec=dict(**partial,jobs=jobs)
        self.assertEqual(len(view.roster(spec,receipts)),48)
        with self.assertRaises(ValueError):
            view.roster(spec,receipts[::-1])
        with self.assertRaises(ValueError):
            view.roster(dict(spec,device=True),receipts)
        with self.assertRaises(ValueError):
            view.roster(dict(spec,jobs=[jobs[0]]*48),[receipts[0]]*48)

    def test_orientation_and_interval(self):
        q = np.array([[0,0,0,1,0,0,0],[0,0,0,.5**.5,0,0,-(.5**.5)]])
        np.testing.assert_allclose(np.degrees(view.bearing(q)),[0,-90])
        self.assertEqual(view.runs([0,1,0,1]),[[20,40],[60,80]])
