"""Independent convex hull oracle. No production geometry helpers."""
from itertools import product
from math import atan2, cos, sin, hypot
from random import Random
import unittest
from s2r_obstruction.clear import audit


def cross(a,b,c):
    return (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])


def hull(points):
    def chain(seq):
        out=[]
        for p in seq:
            while len(out)>1 and cross(out[-2],out[-1],p)<=0:
                out.pop()
            out.append(p)
        return out[:-1]
    ordered=sorted(points)
    return chain(ordered)+chain(reversed(ordered))


def oracle(x,y,yaw,box):
    # Enumerate 16 pairwise corner differences, get an explicit polygon
    # using Andrew's monotone chain, then project the origin to each edge.
    l,b,r,t,_=box
    c,s=cos(yaw),sin(yaw)
    poly=hull([(x+i*c-j*s-u,y+i*s+j*c-v) for i,j,u,v in
               product((-.497,.497),(-.308,.308),(l,r),(b,t))])
    best=float('inf')
    inside=True
    for a,b in zip(poly,poly[1:]+poly[:1]):
        inside &= cross(a,b,(0.,0.))>=0.
        dx,dy=b[0]-a[0],b[1]-a[1]
        f=max(0.,min(1.,-(a[0]*dx+a[1]*dy)/(dx*dx+dy*dy)))
        best=min(best,hypot(a[0]+f*dx,a[1]+f*dy))
    return -best if inside else best


class IndependentGeometry(unittest.TestCase):
    def test_static_512(self):
        rng=Random(671)
        for j in range(512):
            pose=(20+rng.uniform(-3,3),20+rng.uniform(-3,3),rng.uniform(-20,20))
            box=[20-rng.random()*2,20-rng.random()*2,20+rng.random()*2,20+rng.random()*2,1]
            scene={'size':[40,40],'boxes':[box]}
            r=audit(scene,[],[pose],None)
            self.assertAlmostEqual(r['sampled_m'],oracle(*pose,box),places=10,msg=str(j))

    def test_rotating_and_translating_32(self):
        rng=Random(672)
        box=[20.3,19.5,20.8,20.3,1]
        scene={'size':[40,40],'boxes':[box]}
        for j in range(32):
            def draw():
                return 20+rng.uniform(-2,2),20+rng.uniform(-2,2),rng.uniform(-5,5)
            x,y,yaw=draw()
            u,v,h=draw()
            dyaw=atan2(sin(h-yaw),cos(h-yaw))
            r=audit(scene,[],[[x,y,yaw],[u,v,h]],None)
            samples=128
            dense=min(oracle(x+(u-x)*i/samples,y+(v-y)*i/samples,yaw+dyaw*i/samples,box)
                      for i in range(samples+1))
            budget=(hypot(x-u,y-v)+hypot(.497,.308)*abs(dyaw))/(2*samples)
            self.assertLessEqual(r['lower_m'],dense+1e-10,msg=str(j))
            self.assertLessEqual(dense-budget,r['sampled_m']+1e-10,msg=str(j))
            self.assertLessEqual(r['sampled_m']-r['lower_m'],.002000001)

    def test_block_boundary(self):
        r=audit({'size':[200,20],'boxes':[[132,9.9,132.2,10.1,1]]},
                [],[[1,10,0],[170,10,0]],None)
        self.assertGreater(r['substeps'],32768)
        self.assertTrue(r['contact'])
        self.assertAlmostEqual(r['sampled_m'],-.408)

    def test_event_while_outside_map(self):
        r=audit({'size':[20,20],'boxes':[]},[],[[10,10,0],[21,10,0]],None)
        self.assertEqual(r['row'],1)
        self.assertEqual(r['obstacle'],'wall:right')
        self.assertAlmostEqual(r['sampled_m'],-1.497)
