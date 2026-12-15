"""Append-only local experiment. Fixed tasks before rollout. Only simulated actions."""
import sys
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
from pathlib import Path
from . import gate,geometry
from s2r_mission import missions as old
from s2r_mission.branch import c,m,g,require,csv_out

HISTORY=Path('视觉/到位策略01')
TARGET=Path('视觉/跨步复核01')
PRIOR=Path('视觉/停车定位01')
ARMS=('base','prior','screen')
CAM=Path('视觉/本台图像时序01')


def inputs(o):
    src=o/HISTORY
    maps,model,meta=old.inputs(o,src/'训练')
    require(m.load(src/'闭环/冻结.json')['code']==old.files(),'controller version')
    margin,examples=gate.calibrate(src)
    maps,records=geometry.extend(maps)
    pairs=[(s,'sr9') for s in sorted(maps)]+[(s,'fit1') for s in old.STRESS]
    grid=[(s,d,a) for s,d in pairs for a in (ARMS if s in geometry.FRESH else ['screen'])]
    grid.sort(key=lambda x:(x[0] not in geometry.FRESH,x[0] not in ['P06','P36'],x[0],x[2]))
    require(len(grid)==178 and len(set(grid))==178,'grid')
    info=dict(jobs=[list(j) for j in grid],margin=margin,quantile=.90,original=old.POLICY,seed=121244,
        old=old.files(),source=m.sha(src/'SHA256SUMS'),prior=m.sha(o/PRIOR/'SHA256SUMS'),
        code={str(p.relative_to(g.ROOT)):m.sha(p) for p in
            (Path(__file__),Path(gate.__file__),Path(geometry.__file__),gate.PLAN)},noise=meta['noise_ticks'])
    return maps,model,examples,records,info


def method(a):
    require(a in ARMS,'arm')
    return 'base' if a=='base' else 'policy'


def csvpath(out,arm,s,d):
    return out/arm/method(arm)/f'{s}_{d}.json'


def one(job):
    o,out,model,margin,s,d,a=job
    f=csvpath(out,a,s,d)
    require(not f.exists(),'existing result')
    kind=gate.factory(margin) if a=='screen' else c.Terminal
    with patch.object(c,'Terminal',kind):
        rec=old.run((out/a,o/CAM,model,s,d,method(a)))
    require(m.load(f)==rec,'receipt')
    print('finished',s,d,a,rec['entry']['row']['reason'],flush=True)
    return rec


def run(o,out,n):
    maps,model,examples,records,info=inputs(o)
    out.mkdir()
    m.write(out/'地图.json',maps)
    csv_out(out/'留一图.csv',examples)
    csv_out(out/'新图设计.csv',records)
    for a in ARMS:
        p=out/a/method(a)/'45/normal/normal/bounded'
        (p/'DW/ramp').mkdir(parents=True)
        m.write(p/'地图.json',maps)
    m.write(out/'冻结.json',info)
    with ProcessPoolExecutor(n) as pool:
        data=list(pool.map(one,[(o,out,model,info['margin'],*j) for j in info['jobs']]))
    m.write(out/'运行.json',data)
    print('done',len(data))


if __name__=='__main__':run(*map(Path,sys.argv[1:3]),int(sys.argv[3]))
