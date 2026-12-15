import unittest
from types import SimpleNamespace
import numpy as np
from s2r_driveclock import patrol
from s2r_traction.hold_plant import Plant


class Schedule(unittest.TestCase):
    def pair(self):
        w=SimpleNamespace(delay=np.array([8]*4+[0]*12),model=SimpleNamespace(opt=SimpleNamespace(timestep=.0005)))
        p=Plant.__new__(Plant)
        p.delay=list(w.delay)
        p.lag=False
        return w,p

    def test_each_substep(self):
        w,p=self.pair()
        patrol.enable(w,p)
        old=np.arange(96).reshape(16,6)
        new=old+100
        w.previous=old.copy()
        samples=np.concatenate([np.repeat(x[None],b-a,axis=0) for x,a,b in p.intervals(w,new)])
        expected=np.where(np.arange(40)[:,None,None]<np.array([8]*4+[0]*8+[11]*4)[None,:,None],old,new)
        np.testing.assert_array_equal(samples,expected)
        np.testing.assert_array_equal(w.previous,old)
        self.assertEqual(list(w.delay),p.delay)

    def test_preexisting(self):
        w,p=self.pair()
        w.delay[13]=2
        with self.assertRaises(ValueError):
            patrol.enable(w,p)

    def test_clock(self):
        w,p=self.pair()
        w.model.opt.timestep=.001
        with self.assertRaises(ValueError):
            patrol.enable(w,p)

from s2r_driveclock import patrol_metrics as scores


class Measurements(unittest.TestCase):
    def window(self):
        # State at exposure is the endpoint of the previous command.
        a=np.zeros((71,9))
        a[:,0]=np.arange(0,1420,20)
        a[0,1]=.01
        a[50,2]=.002
        a[0,3]=.007
        a[1:,6]=.009
        a[1:,7]=.01
        return a

    def test_interval(self):
        result=scores.window(self.window())
        self.assertAlmostEqual(result['drift_mm'],np.hypot(10,2))
        self.assertAlmostEqual(result['peak_sample_mps'],.007)
        self.assertAlmostEqual(result['peak_physics_mps'],.009)

    def test_missing_tick(self):
        stream=self.window()
        stream[30,0]+=20
        with self.assertRaises(ValueError):
            scores.window(stream)

    def test_invalid_stop(self):
        stream=self.window()
        stream[1,8]=1
        with self.assertRaises(ValueError):
            scores.window(stream)

    def test_substeps_bound_every_sample(self):
        stream=self.window()
        stream[2,3]=.010
        with self.assertRaises(ValueError):
            scores.window(stream)

    def test_missing_station(self):
        self.assertIsNone(scores.delta(None,0))
        self.assertIsNone(scores.delta(1,None))
        self.assertEqual(scores.delta(.5,0),-.5)


class CommonControl(unittest.TestCase):
    def test_timing(self):
        a=np.zeros((4,3))
        b=a.copy()
        b[2,1]=-1e-15
        self.assertEqual(scores.divergence(a,b),2)
        self.assertIsNone(scores.divergence(a,a))
        self.assertIsNone(scores.divergence(a,b[:1]))

    def test_validation(self):
        for invalid in (np.zeros((2,2)),np.array([[0,0,float('nan')]])):
            with self.assertRaises(ValueError):
                scores.divergence(np.zeros((4,3)),invalid)


class CompactReplay(unittest.TestCase):
    def setUp(self):
        import json,gzip
        from pathlib import Path
        self.pair=json.loads(gzip.decompress((Path(__file__).parent/'精简记录/K610.json.gz').read_bytes()))

    def test_changed_geometry(self):
        from s2r_driveclock.patrol_tables import reduce_site
        self.pair['pressure']['hashes']['map']='changed'
        with self.assertRaisesRegex(ValueError,'different map'):
            reduce_site(self.pair)

    def test_clock_or_receipt_edit(self):
        from s2r_driveclock.patrol_tables import reduce_site
        self.pair['pressure']['stations'][0]['contact']['samples'][-1]['rx']+=500
        with self.assertRaisesRegex(ValueError,'early decision'):
            reduce_site(self.pair)

    def test_frame_integrity(self):
        from s2r_driveclock.patrol_tables import reduce_site
        self.pair['probes'][0]['rgb_hex']='00'
        with self.assertRaisesRegex(ValueError,'frame hash'):
            reduce_site(self.pair)

    def test_validation_evidence(self):
        from s2r_driveclock.patrol_tables import reduce_site
        overview,stops,logs,probes=reduce_site(self.pair)
        self.assertEqual((len(stops),len(logs)),(3,2))
        self.assertEqual(overview['unknown_0'],3)
        self.assertEqual(sum(p['arm']=='baseline' and p['vote']==2 for p in probes),3)
