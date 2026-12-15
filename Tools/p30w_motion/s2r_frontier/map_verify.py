"""Static holdout verification. Geometry-only, no access to dynamic rollout logs."""
import csv
import json
import sys
from fractions import Fraction
from hashlib import sha256
from itertools import combinations, pairwise
from math import dist, hypot, isfinite
from pathlib import Path

from patrol30.mission import plan
from . import map_build

FREEZE = '52e62932cb35fb8c770f7c9d93208f6a04e012487bab0cc56b440e1fe5f12636'
RADIUS = 0.8


def check(value, name):
    if not value:
        raise ValueError(name)


def segment_margin(scene, p, q):
    """Minimize distance to each rectangle by piecewise quadratic projection."""
    check(all(map(isfinite, [*p,*q])), 'nonfinite path')
    width, height = scene['size']
    best = min(min(x,width-x,y,height-y) for x,y in (p,q))
    dx, dy = q[0]-p[0], q[1]-p[1]
    for left,bottom,right,top,_ in scene['boxes']:
        bounds = ((p[0],dx,left,right),(p[1],dy,bottom,top))
        # Quadratic terms change exactly at the rectangle's four supporting lines.
        cuts = {0.,1.}
        for start,v,lo,hi in bounds:
            if v:
                cuts.update(t for t in ((lo-start)/v,(hi-start)/v) if 0<t<1)
        for a,b in pairwise(sorted(cuts)):
            linear = square = 0.
            for start,v,lo,hi in bounds:
                mid = start+v*(a+b)/2
                if mid<lo or mid>hi:
                    linear += v*(start-(lo if mid<lo else hi))
                    square += v*v
            t = min(b,max(a,-linear/square)) if square else a
            x, y = p[0]+t*dx, p[1]+t*dy
            best = min(best,hypot(max(left-x,0.,x-right),max(bottom-y,0.,y-top)))
    return best


def strips(rects):
    """Canonical union, normalizing x and y independently and merging shared edges."""
    xs = sorted({x for l,b,r,t in rects for x in (l,r)})
    low, high = min(b for l,b,r,t in rects), max(t for l,b,r,t in rects)
    profile = []
    for a,z in pairwise(xs):
        ys = []
        for b,t in sorted((b,t) for l,b,r,t in rects if l<=a and r>=z):
            if ys and ys[-1][1]>=b:
                ys[-1] = (ys[-1][0],max(t,ys[-1][1]))
            else:
                ys.append((b,t))
        line = tuple(tuple(Fraction(y-low,high-low) for y in span) for span in ys)
        if profile and profile[-1][1]==line:
            profile.pop()
        profile.append((Fraction(z-xs[0],xs[-1]-xs[0]),line))
    return tuple(profile)


def normalized(s):
    """Shape invariant to translation, flips, right-angle rotations and axis scales."""
    rects = []
    for box in s['boxes']:
        l,b,r,t,h = map(lambda f:Fraction(str(f)),box)
        check(0<=l<r<=Fraction(str(s['size'][0])) and 0<=b<t<=Fraction(str(s['size'][1])) and h>0,'invalid solid')
        rects.append((l,b,r,t))
    if not rects:
        return ()
    variants = []
    for _ in range(4):
        variants.append(strips(rects))
        variants.append(strips([(-r,b,-l,t) for l,b,r,t in rects]))
        rects = [(-t,l,-b,r) for l,b,r,t in rects]
    return min(variants)


def inspect_scene(site, s):
    check(site==s['id'] and s['boxes'], 'identifier or solids')
    for (a,b,c,d,_),(l,u,r,v,_) in combinations(s['boxes'],2):
        check(max(a,l)>=min(c,r) or max(b,u)>=min(d,v),'overlap')
    area = sum((r-l)*(t-b) for l,b,r,t,_ in s['boxes'])
    check(abs(area-s['occupied_m2'])<1.e-8,'area')
    home = s['start']
    points = [home,*s['points'],home]
    check(len(points)==5 and len(set(map(tuple,points)))==4,'mission')
    counts,tasks = plan(s)
    check(len(counts)==4 and sum(counts)+3==len(tasks),'task coverage')
    blocked = sum(segment_margin(s,a,b)<RADIUS-1.e-9 for a,b in pairwise(points))
    check(blocked>=2,'no detour')
    p, records = home, []
    for n,(i,q,heading,scan) in enumerate(tasks):
        margin = segment_margin(s,p,q)
        check(margin>=RADIUS-1.e-9,'static clearance')
        if scan:
            check(i<3 and dist(p,q)<1.e-8 and dist(q,points[i+1])<1.e-8,'checkpoint')
        else:
            check(0<dist(p,q)<=2.6+1.e-8,'step length')
        records.append(dict(site=site,step=n,leg=i,inspect=int(scan),x0=p[0],y0=p[1],
                            x1=q[0],y1=q[1],rad=heading,length_m=dist(p,q),clear_m=margin))
        p=q
    check([r['leg'] for r in records if r['inspect']]==[0,1,2] and dist(home,p)<1.e-8,'return')
    length = sum(r['length_m'] for r in records)
    check(14<=len(tasks)<=30 and length<=32,'length or count')
    head = dict(site=site,label=s['label'],family=s['family'],boxes=len(s['boxes']),
                occupied_m2=round(area,6),blocked=blocked,tasks=len(tasks),length_m=length,
                clear_m=min(r['clear_m'] for r in records),layout=s['hash'])
    return head,records


def run(o,out):
    layouts = map_build.generate(o)
    digest = sha256(json.dumps(layouts,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
    check(digest==FREEZE,'changed geometry')
    previous = json.loads((o/map_build.SOURCE).read_text())
    seen = set(map(normalized,previous.values()))
    summaries,steps = [],[]
    for site,s in layouts.items():
        key = normalized(s)
        check(key not in seen,'same normalized geometry')
        seen.add(key)
        head,items = inspect_scene(site,s)
        summaries.append(head)
        steps.extend(items)
    check(len(summaries)==32 and len({s['family'] for s in summaries})>=8,'inventory')
    out.mkdir(exist_ok=True)
    for file,rows in [('静态复核.csv',summaries),('逐段.csv',steps)]:
        with (out/file).open('x',encoding='utf-8-sig',newline='') as f:
            printer = csv.DictWriter(f,fieldnames=list(rows[0]))
            printer.writeheader()
            printer.writerows(rows)
    print('Layouts, stages, direct legs obstructed, total m, minimum margin m, digest')
    print(len(summaries),len(steps),sum(a['blocked'] for a in summaries),
          sum(a['length_m'] for a in summaries),min(a['clear_m'] for a in summaries),digest)


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
