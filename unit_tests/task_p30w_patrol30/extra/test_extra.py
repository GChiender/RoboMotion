import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scenes'))
from test_scenes import normalized,clearance,component,combinations,dist
from patrol30.scenes import scenes
from patrol30.extra import extra
from patrol30.route import itinerary

class Fresh(unittest.TestCase):
    def test_count(self):
        self.assertEqual([r['id'] for r in extra()],[f'P{i}' for i in range(31,37)])
        self.assertEqual({r['family'] for r in extra()},{r['family'] for r in scenes()})
        self.assertEqual(len({normalized(r) for r in scenes()+extra()}),36)
    def test_geometries(self):
        for r in extra():
            with self.subTest(id=r['id']):
                w,h=r['size']
                self.assertTrue(9<=min(w,h)<=max(w,h)<=13)
                for a,b,c,d,z in r['boxes']:
                    self.assertTrue(0<=a<c<=w and 0<=b<d<=h and z>0)
                for (a,b,c,d,_),(p,q,u,v,_) in combinations(r['boxes'],2):
                    self.assertTrue(a>=u or c<=p or b>=v or d<=q)
                free=component(r)
                self.assertEqual(len(r['points']),3)
                for p in [r['start'], *r['points']]:
                    self.assertGreaterEqual(clearance(r,*p),1.1)
                    self.assertIn(tuple(p),free)
    def test_paths(self):
        for r in extra():
            with self.subTest(id=r['id']):
                legs=itinerary(r)
                self.assertEqual(len(legs),4)
                self.assertLessEqual(sum(map(len,legs))+3,48)
                for leg,target in zip(legs,[*r['points'],r['start']]):
                    self.assertLess(dist(leg[-1],target),1e-8)
if __name__=='__main__':unittest.main(verbosity=2)
