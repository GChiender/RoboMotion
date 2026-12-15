import unittest
from s2r_reentry import brake


class Scope(unittest.TestCase):
    def setUp(self):
        self.jobs=[['standard','medium',s,k,'lookout'] for s in ('U801','U812','U814','U822')
                   for k in ('avoid_clear','avoid_left','avoid_right')]

    def test_scope(self):
        self.assertEqual(brake.selected(self.jobs+[['standard','fast',*self.jobs[1][2:]],
             ['4451','medium',*self.jobs[6][2:]],['standard','medium','U823','avoid_clear','lookout']]),self.jobs)

    def test_incomplete(self):
        for wrong in (self.jobs[:-1],self.jobs+self.jobs[:1],self.jobs[:-1]+self.jobs[:1]):
            with self.assertRaises(ValueError):brake.selected(wrong)

import numpy as np
from s2r_reentry import brake_score as score


class Timing(unittest.TestCase):
    def test_wrapped_angles_last_frame_and_missing(self):
        v=np.radians(np.r_[179.,np.full(69,-179.),-178.,-177.])
        r=score.angles(v,0,71,np.radians(180))
        self.assertAlmostEqual(r['start_deg'],-1.)
        self.assertAlmostEqual(r['change1400_deg'],3.)
        self.assertAlmostEqual(r['angle1400_deg'],2.)
        self.assertAlmostEqual(r['peak_deg'],2.)
        self.assertIsNone(score.angles(v,0,69,0.)['angle1400_deg'])
        with self.assertRaises(ValueError):score.angles(v,0,72,0.)
        with self.assertRaises(ValueError):score.angles(np.array([0.,np.nan]),0,1,1.)

    def test_step_id_not_previous_departure(self):
        q=np.array([1,1,1,2,2,2,2,3])
        cmd=np.zeros((8,3));cmd[0,0]=cmd[4,1]=.05
        self.assertEqual(score.segment(q,cmd,3),(5,8))
        self.assertIsNone(score.segment(q,cmd,4))
        with self.assertRaises(ValueError):score.segment(q,cmd[:-1],2)
        cmd[3,2]=np.nan
        with self.assertRaises(ValueError):score.segment(q,cmd,2)

    def test_receipt_clock(self):
        a={key:1 for key in score.CLOCK}
        score.same_clock(a,a,14000,14000)
        for key in score.CLOCK:
            with self.assertRaises(ValueError):score.same_clock(a,dict(a,**{key:2}),14000,14000)
        with self.assertRaises(ValueError):score.same_clock(a,a,13980,14000)

    def test_independent_handoff(self):
        from s2r_crossing.settle_score import compare
        cmd=np.zeros((16,3));cmd[0,0]=.01
        leg=np.zeros((16,12));leg[1:]=1.
        out=leg.copy();out[1:12]=np.arange(1,12)[:,None]/12
        cap=np.arange(16)>0
        self.assertEqual(compare(out,leg,cmd,cap),11)
        with self.assertRaises(ValueError):compare(np.roll(out,1,0),leg,cmd,cap)
        cmd[4,0]=.01
        with self.assertRaises(ValueError):compare(out,leg,cmd,cap)


class Extension(unittest.TestCase):
    def test_complement(self):
        from s2r_reentry import brake_extra as more
        jobs=[['standard','medium',f'U{i}',k,'lookout'] for i in range(801,833) for k in brake.KINDS]
        subset=more.extension(jobs+[['4451','medium',*jobs[0][2:]]])
        self.assertEqual(len(subset),84)
        self.assertFalse({x[2] for x in subset}&set(brake.SITES))
        self.assertCountEqual(jobs,subset+brake.selected(jobs))
        for invalid in (jobs[:-1],jobs+jobs[:1],jobs[:-1]+jobs[-2:-1],
                        jobs[1:]+[['standard','medium','U833','avoid_left','lookout']]):
            with self.assertRaises(ValueError):more.extension(invalid)

    def test_visible_regressions_and_common_time(self):
        from s2r_reentry.brake_all import group
        pairs=[
            dict(site='A',old_passed=1,passed=0,old_peak_deg=2.,peak_deg=3.,completion_delta=None),
            dict(site='A',old_passed=0,passed=1,old_peak_deg=4.,peak_deg=2.,completion_delta=None),
            dict(site='B',old_passed=1,passed=1,old_peak_deg=2.,peak_deg=1.,completion_delta=600),
            dict(site='B',old_passed=1,passed=1,old_peak_deg=2.,peak_deg=3.,completion_delta=-400)]
        stats=group(pairs)
        self.assertEqual((stats['restored'],stats['lost'],stats['peak_worse']),(1,1,2))
        self.assertEqual(stats['common_complete'],2)
        self.assertEqual(stats['median_saved_ms'],100.)
        self.assertIsNone(group(pairs[:2])['median_saved_ms'])
        with self.assertRaises(ValueError):group([])


class Review(unittest.TestCase):
    def test_terminal_hold_before_receipt(self):
        from s2r_reentry.brake_loss import terminal
        commands=np.zeros((8,3))
        commands[2,0]=.15
        steps=np.array([4,4,4,4,4,5,5,5])
        self.assertEqual(terminal(commands,steps),5)
        with self.assertRaises(ValueError):terminal(np.zeros_like(commands),steps)
        with self.assertRaises(ValueError):terminal(commands,steps[:-1])
        commands[7,0]=.12
        with self.assertRaises(ValueError):terminal(commands,steps)
