import unittest
import numpy as np
from s2r_crossdepth import zone
class Exposure(unittest.TestCase):
    def test_not_accumulated(self):
        flag=np.ones(401,bool)
        flag[200]=False
        self.assertEqual(zone.longest(flag),100.)
    def test_exact_threshold(self):
        depth=np.full(2401,-1.)
        depth[1000:1400]=50
        clean=np.zeros(60,bool)
        def check():
            return zone.evidence(depth,np.arange(len(depth))-1100,clean,clean)
        r=check()
        self.assertEqual((r['inside50_ms'],r['cross_mid'],r['body_before_ms'],r['diagnosis']),(200.,1,500.,'measured'))
        depth[1399]=49.99
        self.assertEqual(check()['diagnosis'],'brief_or_shallow')
        clean[0]=True
        self.assertEqual(check()['diagnosis'],'late_or_motion')
    def test_missing_entry(self):
        d=np.full(3201,-.01)
        zero=np.zeros(80,bool)
        r=zone.evidence(d,d,zero,zero)
        self.assertIsNone(r['body_before_ms'])
        self.assertIsNone(r['body_overlap_raw_ms'])
        self.assertEqual((r['diagnosis'],r['exposure_ok'],r['stop_ok']),('no_entry',0,0))
    def test_late_motion_outside(self):
        z=np.zeros(2401,bool);z[1001:1003]=True
        m=np.zeros(60,bool);m[28]=True
        self.assertEqual(zone.timings(z,m),(0,500.5,0.))
        m[25]=True
        self.assertEqual(zone.timings(z,m),(520,-19.5,1.))
        with self.assertRaises(ValueError):zone.timings(z[:-1],m)
    def test_fixed_body(self):
        q=np.tile([0,0,0,1.,0,0,0],(13001,1))
        cfg=dict(reference=4000,at=1400,start=2600,side=1,distance=1.2,target=True,anchor=[0,0,0])
        dep,lat=zone.series(q,cfg)
        self.assertAlmostEqual(dep[9440],700.)
        self.assertAlmostEqual(lat[9440],0.)
        self.assertEqual(dep[10880],-np.inf)
        self.assertEqual(dep[703],-np.inf)
        q[1,3]=0.
        with self.assertRaises(ValueError):zone.series(q,cfg)
        with self.assertRaises(ValueError):zone.series(q[:300],cfg)
