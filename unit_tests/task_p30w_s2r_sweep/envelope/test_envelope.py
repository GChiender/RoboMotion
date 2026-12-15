import unittest
import numpy as np
from s2r_sweep.envelope import sweep, static_clearance

def make(x, y, deg):
    x, y, r = np.broadcast_arrays(x, y, np.deg2rad(deg)/2)
    z = x*0.
    return np.column_stack([x,y,z,np.cos(r),z,z,np.sin(r)])

class Check(unittest.TestCase):
    def test_pure_turn(self):
        p = make(1.2, 4, [-80,80])
        self.assertTrue(sweep(p[:1])['clear'])
        self.assertTrue(sweep(p[-1:])['clear'])
        q = sweep(p)
        self.assertFalse(q['clear'])
        self.assertIsNotNone(q['witness_ms'])
        self.assertTrue(q['first_ms'] < 10 < q['last_ms'])

    def test_static_separate(self):
        p = make([1.,4.], 2., 180.)
        scene = dict(size=[8.,8.], boxes=[[2.,1.9,2.1,2.1,1.]])
        self.assertFalse(static_clearance(p, scene)['clear'])
        self.assertTrue(static_clearance(p[:1], scene)['clear'])

    def test_rounding(self):
        self.assertFalse(sweep(make(.696,4,0))['clear'])
        self.assertTrue(sweep(make(.694,4,0))['clear'])
        self.assertTrue(sweep(make(1.2,4,[179,-179]))['clear'])

    def test_fixed_world_offsets(self):
        p = make(1.8,5.6,0)
        self.assertTrue(sweep(p,x=4.6,low=3.6,high=7.6)['clear'])
        self.assertTrue(sweep(p,x=2.5,low=6.446,high=7.6)['clear'])
        self.assertFalse(sweep(p,x=2.5,low=6.444,high=7.6)['clear'])
        self.assertFalse(sweep(p,x=1.396,low=5.6,high=5.6)['clear'])
        self.assertTrue(sweep(p,x=1.394,low=5.6,high=5.6)['clear'])

    def test_body_sign_and_longitudinal(self):
        p = make(2.6, .3, 90)
        self.assertFalse(sweep(p)['clear'])
        self.assertTrue(sweep(make(2.6,.3,-90))['clear'])
        flipped = p.copy()
        flipped[:,3:7] *= -2.
        self.assertEqual(sweep(flipped),sweep(p))

    def test_knot_between_two_visits(self):
        q = sweep(make([1.,5.,1.],4.,0.),dt_ms=30.)
        self.assertEqual(len(q['windows_ms']), 2)
        self.assertEqual([q['first_ms'],q['last_ms']],[0.,60.])
        self.assertLess(q['windows_ms'][0][1],30)
        self.assertGreater(q['windows_ms'][1][0],30)
        self.assertEqual(q['witness_ms'],0.)

    def test_only_inside_mid_chord(self):
        p = make([1.,1.],[-4.,12.],0)
        q = sweep(p)
        self.assertFalse(q['clear'])
        self.assertLess(q['first_ms'],7.)
        self.assertGreater(q['last_ms'],13.)
        self.assertTrue(2. <= q['witness_y'] <= 6.)

    def test_corner_transit(self):
        # A corner reaches x=2.6 even when no zero-heading box can.
        p = make(.55,4.,[0.,50.])
        self.assertTrue(sweep(p[:1])['clear'])
        self.assertTrue(sweep(p[1:])['clear'])
        self.assertIsNotNone(sweep(p)['witness_ms'])

    def test_corner_to_chord(self):
        p = make([1.,4.],[1.,4.],0.)
        scene = dict(size=[8,8], boxes=[[3.,1.,4.,2.]])
        q = static_clearance(p,scene,radius=.67)
        self.assertAlmostEqual(q['box_m'],np.sqrt(.5))
        self.assertAlmostEqual(q['edge_m'],1)
        self.assertTrue(q['clear'])
        self.assertFalse(static_clearance(p,scene)['clear'])

    def test_no_box_boundary(self):
        q = static_clearance(make(1.5,4,0),dict(size=[2.,9.],boxes=[]))
        self.assertIsNone(q['box_m'])
        self.assertEqual(q['distance_m'],.5)
        self.assertFalse(q['clear'])

    def test_invalid(self):
        for p in ([],[[np.nan]*7],[[1,2,3,0,0,0,0]],make(1.2,4,[0,180]),
                  [[1.,2.,0.,.707,0,.707,0]]):
            with self.assertRaises(ValueError):
                sweep(p)
        for opts in (dict(segment_ms=0),dict(low=7),dict(dt_ms=np.nan),dict(x=np.inf)):
            with self.assertRaises(ValueError):
                sweep(make(1.,4.,0.),**opts)
        with self.assertRaises(ValueError):
            static_clearance(make(1.,4.,0.), dict(size=[8,8],boxes=[[2,3,1,4]]))

    def test_dense_direct_oracle(self):
        # An independent direct projection over 120 x 201 times x 121 line points.
        rng = np.random.default_rng(2606)
        t = np.linspace(0,1,201)
        checked = 0
        for _ in range(120):
            x,y = rng.uniform([-.5,-1],[5,8],size=(2,2)).T
            a = rng.uniform(-180,180)
            b = a+rng.uniform(-175,175)
            out = sweep(make(x,y,[a,b]))
            h = np.deg2rad(a+t*(b-a))[:,None]
            dx = 2.6 - np.interp(t,[0,1],x)[:,None]
            dy = np.linspace(2,6,121)-np.interp(t,[0,1],y)[:,None]
            f = np.round(dx*np.cos(h)+dy*np.sin(h),2)
            l = np.round(dy*np.cos(h)-dx*np.sin(h),2)
            inside = np.any((f>=-.40)&(f<=1.9)&(np.abs(l)<=.84),axis=1)
            checked += int(inside.sum())
            covered = np.zeros_like(t,dtype=bool)
            for left,right in out['windows_ms']:
                covered |= (left<=20*t)&(20*t<=right)
            self.assertFalse((inside & ~covered).any())
            if inside.any():
                self.assertFalse(out['clear'])
        self.assertGreater(checked,1000)
