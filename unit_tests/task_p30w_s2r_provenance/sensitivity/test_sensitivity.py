import unittest
import numpy as np
from s2r_provenance.sensitivity import metric, first, classify, local


class Shadow(unittest.TestCase):
    def test_mean(self):
        x = np.zeros((25,2))
        x[:,0] = .0025
        err, avg = metric(x)
        self.assertTrue((avg[:24] == -1).all())
        self.assertAlmostEqual(avg[24], .0025)
        self.assertEqual(first(np.ones(25, bool), err, avg, .00125), (24,'offset'))
        self.assertEqual(first(np.ones(25, bool), err, np.minimum(avg,.0025), .0025), (None, None))

    def test_cancel(self):
        x = np.zeros((25,2))
        x[::2,0] = .019
        x[1::2,0] = -.019
        err, avg = metric(x)
        self.assertEqual(first(np.ones(25, bool), err, avg, .00125), (None,None))
        self.assertAlmostEqual(avg[-1],.019/25)

    def test_order(self):
        x = np.array([.020,.021,.022])
        avg = np.full(3, -1.)
        self.assertEqual(first(np.array([True,False,True]), x, avg, .0025), (1,'stereo_invalid'))
        self.assertEqual(first(np.ones(3,bool), x, avg, .0025), (1,'mismatch'))

    def test_timing(self):
        for t, label in [(80,'early'), (100,'blind'), (180,'caught'), (200,'late'), (None,'miss')]:
            self.assertEqual(classify(t, 100, 180, 200), label)

    def test_freeze_on_odd_tick(self):
        q = np.arange(12).reshape(6,2)/100
        xy = local(q, 3, 1)
        np.testing.assert_array_equal(xy[:2], q[:2])
        np.testing.assert_allclose(xy[2:], np.tile(q[1], (4,1)))

class Archive(unittest.TestCase):
    @unittest.skipUnless(__import__('os').environ.get('P30_SHADOW_SOURCE'), 'opt-in historical replay')
    def test_rare_case(self):
        from pathlib import Path
        import os
        from s2r_provenance.sensitivity_run import inputs, fixture
        root = Path(os.environ['P30_SHADOW_SOURCE'])
        jobs = inputs(root/'停车定位01', root/'定位更新01')
        job = next(j for j in jobs if j[0]['site']=='P15')
        with np.load(job[1]) as z:
            q = np.vstack([z['warm'][:,:7], z['plant'][:,:7]])
        capture = fixture.Capture(job[2], 'legacy', 32015, .20)
        for i, pose in enumerate(q):
            t = fixture.START+i*20
            capture.tick(t, [round(float(v),6) for v in pose[:2]], pose, False)
            if capture.gate.average is not None and capture.gate.average > .00125:
                break
        self.assertEqual(t,56080)
        self.assertIsNone(capture.gate.fault)
        self.assertAlmostEqual(capture.gate.average*1000, 1.26138647997688)
