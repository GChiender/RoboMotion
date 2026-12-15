from unittest import TestCase
from s2r_unseen import detour
from s2r_unseen.rooms import load,HERE,geom
class Route(TestCase):
    def setUp(self):
        b=load(HERE/'地图冻结.json')
        self.m=b['maps']['Z426'];self.c=b['closures']['Z426']
    def test_comparison(self):
        c=detour.route(self.m,self.c)
        self.assertEqual(c['legs'][:2],self.c['legs'][:2])
        self.assertEqual(c['legs'][3],self.c['legs'][3])
        self.assertNotEqual(c['legs'][2],self.c['legs'][2])
        self.assertEqual(max(x for x,y in c['legs'][2]),16.8)
        self.assertTrue(geom.planner.allowed(self.m,c['reservation'],c['legs']))
    def test_closed(self):
        self.m['boxes'].append([16.,4.,17.,8.,1.5])
        with self.assertRaisesRegex(ValueError,'corridor'):detour.route(self.m,self.c)
