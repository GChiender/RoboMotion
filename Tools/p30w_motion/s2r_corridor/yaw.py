"""Terminal approach speed cap for P84. Offline paired simulations only."""
from concurrent.futures import ProcessPoolExecutor
import math,sys
from pathlib import Path
from unittest.mock import patch
import numpy as np
from s2r_drift import yaw as old, watch
from s2r_drift.yaw import load,sha,require,run,sim,ROOT

FROZEN='4d63fa028b2512be05804c3b7c74c33cd4624e888dfe63f5ad026d48608b3056'
PLAN=ROOT/'unit_tests/task_p30w_s2r_corridor/yaw/plan.md'


def taper(u,along,permit):
    if not permit:return [0.,0.,0.]
    if len(u)!=3 or not all(math.isfinite(x) for x in (*u,along)):raise ValueError('invalid speed')
    v=list(u)
    if .024<along<.100:
        v[0]=min(v[0],.095+(.15-.095)*(along-.024)/.076)
    return v


def grid():
    for mode in ('local','bounded_ease','bounded_cap','cap'):
        for site,surface in [('P84','DW'),('P84','D'),('P81','DW'),('P82','DW'),('P83','DW'),('P90','D')]:
            if mode!='cap' and (site,surface)!=('P84','DW'):continue
            for model in ('sr9','fit1'):yield mode,site,surface,model


def simulate(job):
    root,cam,mode,site,surface,model=job
    out=root/mode
    logs=[]
    def approach(q,goal,h,permit):
        along,err=old.geometry(q,goal,h)
        ease=old.adjust(q,goal,h,permit,'ease')
        enabled=mode!='bounded_ease' and (mode!='local' or math.dist(goal,[1.4,3.1])<1.e-8)
        new=taper(ease,along,permit) if enabled else ease
        logs.append([len(logs)*20,int(permit),*q[:2],sim.gc.heading(q),*goal,h,along,err,*ease,*new])
        return new
    brake=watch.Bounded if mode.startswith('bounded') else run.brake.Brake
    with patch.object(sim.gc,'approach',approach),patch.object(run.brake,'Brake',brake):
        r=run.run((out,cam,site,surface,model,'ramp','normal'))
    folder=out/surface/'ramp'/r['folder']
    with (folder/'接近.npz').open('xb') as f:np.savez_compressed(f,log=logs)
    return dict(mode=mode,record=r,approach=sha(folder/'接近.npz'))


def main(src,original,cam,out):
    run.g.d.offline()
    old.locked(original,src,cam)
    require(sha(original/'SHA256SUMS')==FROZEN,'unsealed')
    maps=old.archive(src)
    require(load(original/'迁移/地图.json')==maps==load(original/'ease/地图.json'),'layout')
    jobs=list(grid())
    require(len(jobs)==len(set(jobs))==18,'matrix')
    out.mkdir()
    files=[PLAN,Path(__file__),Path(old.__file__),Path(run.__file__),Path(run.brake.__file__),Path(watch.__file__)]
    run.write(out/'冻结.json',dict(plan=jobs,old=FROZEN,inputs={str(p.relative_to(ROOT)):sha(p) for p in files},
        timing=run.route.MANIFEST,prior={s:sha(original/s/'运行.json') for s in ('迁移','ease')}))
    for mode in sorted(set(x[0] for x in jobs)):
        f=out/mode
        f.mkdir()
        run.write(f/'地图.json',maps)
        for tag in sorted(set(x[2] for x in jobs if x[0]==mode)):(f/tag/'ramp').mkdir(parents=True)
    with ProcessPoolExecutor(4) as pool:
        results=list(pool.map(simulate,[(out,cam,*x) for x in jobs]))
    run.write(out/'运行.json',results)


if __name__=='__main__':main(*map(Path,sys.argv[1:]))
