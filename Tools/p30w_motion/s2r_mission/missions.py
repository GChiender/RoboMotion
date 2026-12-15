"""Locked full-route paired validation, virtual SR9 and fit1 only."""
import sys
from pathlib import Path
from unittest.mock import patch
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from . import layouts,fit,branch,controller as c
from .branch import sim,m,trials,require,g
POLICY='de6380d9a994a870580be5e6085c4f1601409ec40bf19a0ba4946215717a46e4'
STRESS=('P31','P46','P69','P101','P110','P120')
HERE=branch.PLAN.with_name('holdout.md')

def files():
    return {**branch.files(),**m.files('lens'),**{str(f.relative_to(g.ROOT)):m.sha(f)
       for f in [Path(__file__),Path(layouts.__file__),Path(fit.__file__),HERE,Path(sim.gc.approach.__code__.co_filename)]}}

def cohort(s):
    if s in branch.SITES[:16]:return 'train'
    if s in branch.SITES[16:]:return 'diagnostic'
    if int(s[1:])<=100:return 'regression'
    return 'novel'

def jobs(maps):
    seeds=[('P'+str(i),'sr9',arm) for i in range(101,121) for arm in ('base','policy')]
    seeds+=[(s,'fit1',arm) for s in STRESS for arm in ('base','policy')]
    seeds+=[(s,'sr9','policy') for s in sorted(maps) if cohort(s)!='novel']
    require(len(seeds)==len(set(seeds))==132,'batch')
    return seeds

def inputs(o,trained):
    v=o/'视觉'
    maps,meta=trials.inputs(o/'备份/全场母源.npz',v/'动静切换01',v/'本台图像时序01',v/'独立滑移01',v/'停车定位01')
    require(m.sha(v/'定位更新01/SHA256SUMS')==branch.SOURCE,'archive')
    maps.update(layouts.make(maps))
    require(m.sha(trained/'policy.npz')==POLICY==m.load(trained/'冻结.json')['model'],'model')
    with np.load(trained/'policy.npz',allow_pickle=False) as model:data=dict(model)
    return maps,data,meta

def run(job):
    root,cam,model,s,d,method=job
    out=root/method
    decision=[]
    log=[]
    gate=c.Terminal(model if method=='policy' else None)
    def approach(q,xy,h,permit):
        raw=m.yaw.BASE(q,xy,h,permit)
        theta=sim.gc.heading(q)
        desired=gate.tick(*q[:2],theta,xy,h,raw,permit)
        if gate.decision:
            x,ok,gain=gate.decision
            decision.append([len(log),int(ok),gate.action,*x,*gain])
        log.append([int(permit),gate.action,*raw,*desired])
        return desired

    with m.scenario('lens'),patch.object(sim.gc,'approach',approach):
        rec=m.routes.old.run((out/'45',cam,s,'DW',d,'normal'))
    row=rec['row']
    local=out/'45/normal'/row['folder']
    with (local/'actions.npz').open('xb') as f:
        np.savez_compressed(f,log=log,decision=np.asarray(decision).reshape(-1,18))
    item=dict(site=s,model=d,method=method,entry=rec,cohort=cohort(s),actions=m.sha(local/'actions.npz'))
    m.write(out/f'{s}_{d}.json',item)
    return item

def main(o,trained,out,n):
    maps,model,meta=inputs(o,trained)
    grid=jobs(maps)
    out.mkdir()
    m.write(out/'地图.json',maps)
    m.write(out/'冻结.json',dict(**meta,jobs=grid,code=files(),policy=POLICY,training=m.sha(trained/'冻结.json'),
        maps=m.sha(out/'地图.json'),model='SR9 plus six paired fit1 conditions',surface='DW',seed=871,depth=m.optics.CAL,
        extrinsic=45,previous=trials.PRIOR,angle_deg=5,position_m=.08,permission_source='offline_hybrid'))
    for arm in ('base','policy'):
        p=out/arm/'45/normal/normal/bounded'
        (p/'DW/ramp').mkdir(parents=True)
        m.write(p/'地图.json',maps)
    with ProcessPoolExecutor(n) as pool:
        rows=list(pool.map(run,[(out,o/'视觉/本台图像时序01',model,*j) for j in grid]))
    m.write(out/'运行.json',rows)
if __name__=='__main__':main(*map(Path,sys.argv[1:4]),int(sys.argv[4]))
