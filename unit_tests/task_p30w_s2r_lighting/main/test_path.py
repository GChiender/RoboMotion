import unittest,copy
from s2r_lighting import path
from s2r_lighting.run import PRIOR,load,GROUPS
from s2r_jointpatrol.layouts import geom
class Return(unittest.TestCase):
    def test_changed_segment(self):
        cfg=load(PRIOR/'空场/设计.json')['cases'][GROUPS['空场']]['cfg']
        expected=copy.deepcopy(cfg)
        for c in expected['closures'].values():c['legs'][-1][-2][0]=1.2
        out=path.shift(cfg)
        self.assertEqual(out['closures']['W101']['legs'][-1][-2],[1.2,5.6])
        self.assertEqual(cfg['closures']['W101']['legs'][-1][-2],[.8,5.6])
        self.assertTrue(out==expected)
        for s,c in out['closures'].items():
            self.assertTrue(geom.planner.allowed(out['maps'][s],c['reservation'],c['legs']))
    def test_unexpected_docking(self):
        cfg=load(PRIOR/'后向/设计.json')['cases'][GROUPS['后向']]['cfg']
        cfg['closures']['W101']['legs'][-1][-1][0]=2.0
        with self.assertRaises(ValueError):path.shift(cfg)
