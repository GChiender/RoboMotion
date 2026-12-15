"""Change exactly one return waypoint, without moving a station, the home or a wall."""
from pathlib import Path
from copy import deepcopy
import sys
from s2r_jointpatrol.layouts import geom
from . import run
from .context import HERE
from .run import require,sha

def shift(cfg):
    out=deepcopy(cfg)
    for s,c in out['closures'].items():
        m=out['maps'][s]
        leg=c['legs'][-1]
        if leg[-2:]!=[[.8,5.6],[1.8,5.6]] or m['start']!=leg[-1]:
            raise ValueError('different home or approach')
        leg[-2][0]=1.2
        require(geom.planner.allowed(m,c['reservation'],c['legs']),'route denied '+s)
    return out

def plan(group):
    spec=run.plan(group)
    key=run.GROUPS[group]
    # Separate copy detaches the originally shared closures from unrelated batches.
    d=deepcopy(spec['cases'][key])
    d['cfg']=shift(d['cfg'])
    spec['cases'][key]=d
    spec['return_change']={p.name:sha(p) for p in [Path(__file__),HERE/'改线计划.md',Path(geom.planner.__file__)]}
    return spec

def invoke(root,n,spec):
    require(spec['return_change']==plan(root.name)['return_change'],'not pinned')
    run.invoke(root,n,spec)
    require(spec['return_change']==plan(root.name)['return_change'],'drift')

if __name__=='__main__':
    dest=Path(sys.argv[1])
    spec=plan(dest.name)
    if len(sys.argv)>3:
        spec['jobs']=[j for j in spec['jobs'] if j[1] in sys.argv[3:]]
        require(len(spec['jobs'])==len(sys.argv)-3,'sites')
    invoke(dest,int(sys.argv[2]),spec)
