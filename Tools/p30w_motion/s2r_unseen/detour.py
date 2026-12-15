"""Separate follow-up, same thresholds and hazard times. Never overwrites holdout grades."""
from copy import deepcopy
from pathlib import Path
from math import dist,ceil
from unittest.mock import patch
import sys
from .rooms import geom,require,load,sha,write,HERE
from . import run,rating
SITE='Z426'

def route(m,c):
    out=deepcopy(c)
    p,q=m['points'][1:]
    x=m['size'][0]-1.2
    way=[p,[x,p[1]],[x,q[1]],q]
    leg=[]
    for a,b in zip(way,way[1:]):
        count=ceil(dist(a,b)/2.6)
        leg.extend([[u+(v-u)*i/count for u,v in zip(a,b)] for i in range(1,count)])
        leg.append(b)
    out['legs'][2]=leg
    require(geom.planner.allowed(m,out['reservation'],out['legs']),'corridor')
    return out
def plan(g):
    spec=run.plan(g)
    spec['jobs']=[j for j in spec['jobs'] if j[1]==SITE]
    key=spec['jobs'][0][0]
    cfg=spec['cases'][key]['cfg']
    cfg['closures'][SITE]=route(cfg['maps'][SITE],cfg['closures'][SITE])
    spec['followup']=dict(plan=sha(HERE/'补测计划.md'),source=sha(Path(__file__)),site=SITE)
    return spec
def invoke(root):
    g=root.name;spec=plan(g)
    with run.scene(g),patch.object(run.base.upstream,'source',run.checked):
        run.lit.invoke(root,1,spec)

def check(root,out):
    g=root.name
    spec=plan(g)
    with patch.object(run,'plan',lambda k:spec if k==g else None):
        rating.evaluate(root,out,1)
if __name__=='__main__':
    root=Path(sys.argv[2])
    if sys.argv[1]=='run':invoke(root)
    elif sys.argv[1]=='check':check(root,root.parent/'核验')
    else:raise ValueError('mode')
