"""Static route diagnostic on original (unrestricted) benchmark layouts. Simulator only."""
import math
from patrol30 import route

def proposal(scene,leg):
    if len(leg)<3:return leg,'short_plan'
    a,b,c=leg[-3:]
    d=math.dist(b,c)
    if not d>0 or not all(math.isfinite(q) for p in (a,b,c) for q in p):raise ValueError('waypoint')
    if d>=1.-1.e-8:return leg,'sufficient'
    e=[z+(u-z)*1.6/d for u,z in zip(b,c)]
    if not .4-1e-9<=math.dist(a,e)<=2.6+1e-9:return leg,'length'
    if sum((q-p)*(r-q) for p,q,r in zip(a,e,c))<=1.e-9:return leg,'turn'
    if not route.clear(scene,a,e) or not route.clear(scene,e,c):return leg,'clearance'
    if abs(math.dist(e,c)-1.6)>1e-8:raise ValueError('extension')
    return [*leg[:-2],e,c],'extended'
