import unittest
from s2r_jointloop.camera_run import source_faults


class Capture(unittest.TestCase):
    def test_timely_sequence_is_insufficient(self):
        self.assertEqual(source_faults(1,0,1396000000),['capture_gap'])
        self.assertEqual(source_faults(2,1,100000000),[])
        self.assertEqual(source_faults(3,1,100000000),['sequence'])

class Clocks(unittest.TestCase):
    def test_no_future_and_no_asymmetric_alias(self):
        from s2r_jointloop.camera_clock import anchor
        stamps=[100,200,300,400];hosts=[180,240,335,430]
        # Latest sample not yet received, minimum of available offsets is 40.
        self.assertEqual(anchor(stamps,hosts,330,334), (370,1))
        self.assertEqual(anchor(stamps,hosts,300,335), (335,2))
        self.assertEqual(anchor(stamps,hosts,50,179), (None,-1))

    def test_terminal_and_midgap(self):
        from s2r_jointloop.camera_clock import timeouts
        times=[0,10,20,44,45]
        times=[n*1000000 for n in times]
        data=([1,2,3,4,5],times,[1]*5,[1,2,3,4,5])
        out=timeouts(data,'imu',0)
        self.assertEqual([x['at_ns'] for x in out],[40000001,65000001])
        self.assertEqual(out[-1]['gap_ns'],None)

class Output(unittest.TestCase):
    def test_strict_budget_and_corner(self):
        from s2r_jointloop.camera_release import issues
        U=1000000
        self.assertEqual(issues(250*U,0,250*U,10*U),[])
        self.assertEqual(issues(250*U,1,250*U,10*U),['age'])
        self.assertEqual(issues(200*U,0,250*U+1,10*U),['gap'])
        self.assertEqual(issues(200*U,0,100*U,10*U+1),['sync'])

class Scaling(unittest.TestCase):
    def test_full_field(self):
        from s2r_jointloop.camera_small import inverse
        self.assertEqual(inverse([0,0,768,432],432,768),[0,0,1280,720])
        self.assertEqual(inverse([12,12,96,60],432,768),[20,20,160,100])
        with self.assertRaises(ValueError):inverse([0,0,2,3],500,700)

    def test_score_lost(self):
        from s2r_jointloop.camera_small import change
        a=dict(alarm=True,near=1,uncertain=0,people=1)
        b=dict(alarm=True,near=0,uncertain=0,people=0)
        self.assertEqual(change(a,b)['lost_people_risk'],True)
        self.assertFalse(change(a,b)['lost_alarm'])

class Cadence(unittest.TestCase):
    def test_whole_tick_and_new_result(self):
        from s2r_jointloop.camera_score import window
        U=1000000
        def row(i,t,age):
            return dict(ready_ns=t*U,stamp_ns=(t-age)*U,conversion_ns=0,invalid=[],alarm=False,
                        early=[],strict_links=True)
        v=[row(0,300,230),row(1,320,230),row(2,420,231)]
        out=window(v,[],20)
        self.assertEqual(out['local_new_clear'],2)
        self.assertEqual(out['best_run'],2)
        self.assertEqual(out['repeat'],80)
        self.assertEqual(window(v,[(301*U,'rx')],20)['best_run'],1)
        v[0]['alarm']=True
        self.assertEqual(window(v,[],20)['best_run'],1)
