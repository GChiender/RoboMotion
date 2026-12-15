"""Development-only waypoint placement experiment. No budget or speed changes."""
import math,sys
from pathlib import Path
from copy import deepcopy
from . import formal,run
from .run import HERE,sha,require
from s2r_sweep import layout as geom

def move(start,legs):
    first,second=legs[0][:2]
    if math.dist(start,second)<.9 or math.dist(first,[(a+b)/2 for a,b in zip(start,second)])>1e-8:
        raise ValueError('not the original straight segment')
    legs[0][0]=[a+.30*(b-a) for a,b in zip(start,second)]

def design():
    spec=formal.design('matched')
    jobs=[j for j in spec['jobs'] if j[3]=='forecast']
    cases={k:deepcopy(v) for k,v in spec['cases'].items() if k.startswith('forecast')}
    for d in cases.values():
        cfg=d['cfg']
        for s in run.prior.PILOT:
            c=cfg['closures'][s];m=cfg['maps'][s]
            move(m['start'],c['legs'])
            require(geom.planner.allowed(m,c['reservation'],c['legs']),'blocked')
            for k in ('avoid_left','avoid_right'):run.geometry(d,s,k)
    d=cases['empty']=deepcopy(cases['forecast900'])
    d['tasks']=d['cfg']['jobs']=[[s,'avoid_clear','lookout'] for s in run.prior.PILOT]
    jobs.extend([['empty',s,'avoid_clear','forecast',0,.55,False] for s in run.prior.PILOT])
    return dict(spec,stage='short',cases=cases,jobs=jobs,
        segment={p.name:sha(p) for p in [Path(__file__),HERE/'短段计划.md']})

if __name__=='__main__':formal.invoke(Path(sys.argv[1]),int(sys.argv[2]),design())
