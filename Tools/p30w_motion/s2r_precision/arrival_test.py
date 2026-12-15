"""Additional whole route comparisons, with frozen supplementary correction."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch
import math,sys
import numpy as np
from . import arrival,arrival_side,arrival_run as old
from .arrival_run import routes,paths,g,sha,load,write,yaw,require,DEV,REG

PLAN=old.PLAN.with_name('side.md')

def residual(x,y,gx,gy,h):
    return (gy-y)*math.cos(h)-(gx-x)*math.sin(h)


def simulate(job):
    root,cam,site,mode=job
    local=root/mode
    log=[]
    def control(q,goal,h,permit):
        raw=yaw.BASE(q,goal,h,permit)
        a,e=yaw.geometry(q,goal,h)
        side=residual(*q[:2],*goal,h)
        candidate=arrival_side.bend(arrival.correct(raw,a,e,permit),a,side,permit)
        log.append((len(log)*20,int(permit),*q[:2],g.sim.gc.heading(q),*goal,h,a,e,*raw,*candidate))
        return candidate
    with patch.object(g.sim.gc,'approach',control):
        r=routes.trial((local,cam,site,'sr9',45))
    require('error' not in r,'trial')
    log_file=local/(site+'.npz')
    with log_file.open('xb') as f:np.savez_compressed(f,log=log)
    return dict(mode=mode,site=site,record=r,control=sha(log_file))


def main(o,out):
    data,src,cam,prior,ref=paths(o)
    maps,info=routes.prepare(data,src,cam,prior)
    design=load(out/'冻结.json')
    for k,v in info.items():require(v==design[k],k)
    for k,v in design['sources'].items():require(sha(g.ROOT/k)==v,k)
    jobs=[(s,'侧差修正') for s in DEV+REG]
    files=[Path(__file__),Path(arrival_side.__file__),PLAN]
    write(out/'补充冻结.json',dict(sources={str(p.relative_to(g.ROOT)):sha(p) for p in files},
        previous=sha(out/'运行.json'),jobs=jobs,base=sha(out/'冻结.json')))
    folder=out/'侧差修正/45/normal/normal/bounded'
    (folder/'DW/ramp').mkdir(parents=True)
    write(folder/'地图.json',maps)
    with ProcessPoolExecutor(6) as pool:results=list(pool.map(simulate,[(out,cam,*j) for j in jobs]))
    write(out/'补充运行.json',results)


if __name__=='__main__':main(*map(Path,sys.argv[1:]))
