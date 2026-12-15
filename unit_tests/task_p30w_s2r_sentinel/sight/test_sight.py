import unittest
import numpy as np
from s2r_sentinel import sight_field as sf


class TestSight(unittest.TestCase):
    def test_s1_occlusion(self):
        scene = dict(size=[6,6], boxes=[[2,2,3,3,1]])
        mask = sf.visible(scene, 1, 2, np.array([1, 1.5, 3, 4, 3, 5]), np.array([4, 2, 2, 4, 5, 0]))
        np.testing.assert_array_equal(mask, [True, True, False, False, True, True])

    def scene(self):
        return dict(size=[10,10], start=[2.,5.], boxes=[])

    def test_s2_open(self):
        s = self.scene()
        for side in (1,-1):
            c = sf.flank(s, [[4,5]], {}, side)
            r = sf.profile(s, c)
            self.assertEqual(r['space_ms'], 4015)
            self.assertEqual(r['range_ms'], 260)
            self.assertEqual(r['range_margin_ms'], 160)
            self.assertEqual(r['rear_ms'], 0)
            self.assertIn(r['front_ms'], range(985,988))
            self.assertEqual(r['extension900'], 1)
            self.assertEqual(r['extension900_front_ms'], 775)
            self.assertEqual(r['front_first_ms'], r['front_ms'])

    def test_s3_wall(self):
        s = self.scene()
        # Narrow first wall blocks approach despite empty space behind it.
        s['boxes'] = [[3.25,5.99,3.55,6.01,2]]
        c = sf.flank(s, [[4,5]], {}, -1)
        self.assertEqual(sf.profile(s,c)['space_ms'], 5)
        self.assertEqual(sf.profile(s,c)['extension900'], 0)
        s['boxes'][0][1] = 5.95
        self.assertEqual(sf.profile(s,c)['space_ms'], 0)

    def test_s4_first_or_reject(self):
        s = self.scene()
        self.assertIsNone(sf.first(s, [[[3,5]]]))
        self.assertEqual(sf.first(s, [[[3,5],[5,5]]]), (2,[3,5],[5,5]))

    def test_s5_station(self):
        s = self.scene()
        c = sf.flank(s, [[4,5]], {}, 1)
        r = sf.profile(s,c)
        self.assertLess(r['wait50_ms'],r['wait25_ms'])
        self.assertLess(r['wait25_ms'],r['v10_ms'])
        self.assertLess(r['v10_ms'],r['v15_ms'])
        self.assertLess(r['v15_ms'],r['front_ms'])
        self.assertEqual(sf.time_windows(np.array([True,False,True,True])), (4,1))
        self.assertEqual(sf.time_windows(np.array([],dtype=bool)), (0,0))

    def test_s6_frozen(self):
        from s2r_sentinel.sight_maps import detours, design
        rows = list(detours(design()))
        self.assertEqual(len(rows),16)
        self.assertEqual([r['site'] for r in rows if r['status'] != 'ok'], ['N417']*2)
        self.assertEqual({r['anchor_x'] for r in rows if r['site']=='N412'}, {.8600000000000001})
        self.assertEqual({r['side'] for r in rows if r['status']=='ok'}, {-1,1})

    def test_s7_extended(self):
        from s2r_sentinel.sight_reach import screening
        s = self.scene()
        c = sf.flank(s, [[4,5]], {}, 1)
        r = screening(s,c)
        self.assertEqual(r['lead_cap_ms'],2000)
        self.assertEqual(r['wide_ms'],1875)
        self.assertEqual(r['screen_ms'],475)

    def test_s7_detour_bound(self):
        from s2r_sentinel.sight_maps import design
        from s2r_sentinel.sight_reach import screening
        from s2r_detour.approach import cross
        from patrol30 import route
        cfg = design()
        checked = 0
        for key in ('avoid_plus','avoid_minus'):
            for site, c in cfg['conditions'][key].items():
                if not cfg['closures'][site]['legs']:
                    continue
                scene = cfg['maps'][site]
                r = screening(scene,c)
                p = cross(c,True,c['start'])
                extension = cross(c,True,c['start']-900)
                self.assertEqual(r['lead_cap_ms']>=900,route.clear(scene,p,extension,.14))
                checked += 1
        self.assertEqual(checked, 14)
