"""Compare the original and one fixed approach rule on matched scenes, in simulation only."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch
import sys
import numpy as np
from s2r_corridor import routes
from s2r_drift import yaw
from s2r_corridor.routes import g,load,write,sha,require
from . import arrival

DEV=('P31','P46','P69')
REG=('P24','P25','P47','P66','P84','P01','P38','P33','P36')
PLAN=g.ROOT/'unit_tests/task_p30w_s2r_precision/arrival/plan.md'


def paths(o):
    base=o/'视觉'
    return o/'备份/全场母源.npz',base/'动静切换01',base/'本台图像时序01',base/'独立滑移01',base/'视场巡检01/双向对照'


def simulate(job):
    root,cam,site,mode=job
    local=root/mode
    log=[]

    def control(q,goal,h,permit):
        raw=yaw.BASE(q,goal,h,permit)
        a,e=yaw.geometry(q,goal,h)
        candidate=arrival.correct(raw,a,e,permit) if mode=='提前修正' else raw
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
    design=load(ref/'冻结.json')
    for k,v in info.items():require(v==design[k],k)
    require(design['script']==sha(Path(routes.__file__)) and g.sim.gc.approach is yaw.BASE,'control')
    jobs=[(s,m) for s in DEV for m in ['原方案','提前修正']]+[(s,'提前修正') for s in REG]
    out.mkdir()
    files=[Path(x.__file__) for x in [arrival,yaw,routes,routes.mount,sys.modules[yaw.BASE.__module__]]]
    files.extend([PLAN,Path(__file__)])
    write(out/'冻结.json',dict(**info,reference=sha(ref/'冻结.json'),previous=sha(ref/'运行.json'),
        sources={str(p.relative_to(g.ROOT)):sha(p) for p in files},jobs=jobs))
    for mode in ('原方案','提前修正'):
        folder=out/mode/'45/normal/normal/bounded'
        (folder/'DW/ramp').mkdir(parents=True)
        write(folder/'地图.json',maps)
    with ProcessPoolExecutor(6) as pool:results=list(pool.map(simulate,[(out,cam,*j) for j in jobs]))
    write(out/'运行.json',results)


if __name__=='__main__':main(*map(Path,sys.argv[1:]))
