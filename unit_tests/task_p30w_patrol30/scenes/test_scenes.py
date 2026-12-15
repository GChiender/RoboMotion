import json
import unittest
from patrol30.scenes import scenes


class Maps(unittest.TestCase):
    def test_s1_catalogue(self):
        rows = scenes()
        self.assertEqual(len(rows), 30)
        self.assertEqual([r['id'] for r in rows], [f'P{i:02}' for i in range(1,31)])
        self.assertEqual(len({r['name'] for r in rows}), 30)
        self.assertEqual(json.loads(json.dumps(rows, allow_nan=False)), scenes())
        for r in rows:
            self.assertEqual(set(r), set("id name family challenge size start points boxes".split()))
            self.assertTrue(r['name'] and r['family'] and r['challenge'] and r['boxes'])
            self.assertEqual(len(r['points']), 3)

    def test_s4_waypoint_clearance(self):
        for r in scenes():
            with self.subTest(id=r['id']):
                for x,y in [r['start'], *r['points']]:
                    self.assertEqual((x*5,y*5),(round(x*5),round(y*5)))
                    self.assertGreaterEqual(clearance(r,x,y),1.10)

def clearance(r,x,y):
    import math
    w,h = r['size']
    return min(x,y,w-x,h-y,*(math.hypot(max(a-x,x-c,0),max(b-y,y-d,0))
                               for a,b,c,d,z in r['boxes']))

from collections import deque
from itertools import combinations
from math import ceil, dist


def normalized(r):
    """Canonical D4 signature of filled 20 cm floor cells, ignoring height."""
    w,h = (round(n*5) for n in r['size'])
    cells=set()
    for box in r['boxes']:
        a,b,c,d = (round(n*5) for n in box[:4])
        cells.update((i,j) for i in range(a,c) for j in range(b,d))
    variants=[]
    for _ in range(4):
        variants.append((w,h,tuple(sorted(cells))))
        variants.append((w,h,tuple(sorted((w-x-1,y) for x,y in cells))))
        cells={(y,w-x-1) for x,y in cells}
        w,h=h,w
    return min(variants)


def component(r):
    """Independent four-neighbour flood fill with square padding."""
    w,h = (round(n*5) for n in r['size'])
    def free(i,j):
        x,y=i/5,j/5
        return (4 <= i <= w-4 and 4 <= j <= h-4 and
                all(max(a-x,x-c,b-y,y-d) >= .8-1e-9 for a,b,c,d,_ in r['boxes']))
    start=tuple(round(n*5) for n in r['start'])
    seen={start}
    pending=deque([start])
    while pending:
        i,j=pending.popleft()
        for k in [(i+1,j),(i-1,j),(i,j+1),(i,j-1)]:
            if k not in seen and free(*k):
                seen.add(k)
                pending.append(k)
    return {(i/5,j/5) for i,j in seen}


class Solids(unittest.TestCase):
    def test_s2_dimensions(self):
        for r in scenes():
            with self.subTest(id=r['id']):
                w,h=r['size']
                self.assertTrue(9<=min(w,h)<=max(w,h)<=15)
                for a,b,c,d,height in r['boxes']:
                    self.assertTrue(0<=a<c<=w and 0<=b<d<=h and height>0)
                    for x in (a,b,c,d):
                        self.assertAlmostEqual(x*5,round(x*5))
                for (a,b,c,d,_),(p,q,u,v,_) in combinations(r['boxes'],2):
                    self.assertTrue(a>=u or c<=p or b>=v or d<=q)

    def test_s3_distinct(self):
        self.assertEqual(len({normalized(r) for r in scenes()}),30)
        case=scenes()[2]
        w,_=case['size']
        mirror=[[w-c,b,w-a,d,z+1] for a,b,c,d,z in case['boxes']]
        self.assertEqual(normalized(case), normalized(dict(case,boxes=mirror)))

    def test_s5_continuity(self):
        for r in scenes():
            with self.subTest(id=r['id']):
                reachable=component(r)
                self.assertEqual(len(set(map(tuple,[r['start'],*r['points']]))),4)
                self.assertTrue(all(tuple(p) in reachable for p in r['points']))

    def test_s6_isolation(self):
        gate=scenes()[20]
        gate['boxes'][0][3]=4.2
        self.assertNotIn(tuple(gate['points'][0]),component(gate))
        self.assertEqual(scenes()[20]['boxes'][0][3],3)


class PlannerIntegration(unittest.TestCase):
    def test_s7_itinerary(self):
        from patrol30.route import itinerary
        for r in scenes():
            with self.subTest(id=r['id']):
                route=itinerary(r)
                self.assertEqual(len(route),4)
                self.assertLessEqual(sum(map(len,route))+3,48)
                p=r['start']
                for leg,target in zip(route,[*r['points'],r['start']]):
                    self.assertLess(dist(leg[-1],target),1e-8)
                    for q in leg:
                        L=dist(p,q)
                        self.assertTrue(0<L<=2.6+1e-8)
                        n=ceil(L/.02)
                        for k in range(n+1):
                            xy=[a+(b-a)*k/n for a,b in zip(p,q)]
                            self.assertGreaterEqual(clearance(r,*xy),.8-1e-8)
                        p=q


if __name__=='__main__':
    unittest.main()
