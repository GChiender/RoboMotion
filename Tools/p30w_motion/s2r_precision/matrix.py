"""Matched parking sensor experiments, no network, no physical motion."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager,ExitStack
from pathlib import Path
from unittest.mock import patch
import sys,traceback
from s2r_corridor import mount,routes,records,score
from s2r_jointloop import land,land_camera
from s2r_drift import yaw
from s2r_drift.run import g,sim,watch,load,write,sha,require
from . import optics,arrival

TEST=g.ROOT/'unit_tests/task_p30w_s2r_precision/main'
OLD='bbaa6c4daeb302b9e0c5a3dea5e0b835e85b371e56af111bafd8bf9b0c2d1642'
FIRST=('P42','P04','P19','P31','P46','P69','P11','P24','P25','P47','P66','P33','P36')
FAULT=('P04','P19','P42','P84','P90')

def steer(q,xy,h,permit):
    return arrival.correct(yaw.BASE(q,xy,h,permit),*yaw.geometry(q,xy,h),permit)

def files(mode):
    mods=[optics,mount,routes,records,score,land,land_camera,watch,sim,routes.old,routes.old.s,routes.old.s.m]
    if mode=='steer':mods+=[yaw,arrival]
    names=[Path(m.__file__) for m in mods]+[Path(__file__),TEST/'plan.md']
    return {str(n.relative_to(g.ROOT)):sha(n) for n in names}

def grid(mode,maps):
    order=FIRST+tuple(sorted(set(maps)-set(FIRST)))
    if mode in ('lens','steer'):return [(s,'sr9','normal') for s in order]
    if mode=='late':
        return [(s,d,c) for s in FAULT for c in ('common','common_slow') for d in ('sr9','fit1')]
    raise ValueError('unknown trial')

@contextmanager
def scenario(mode):
    with ExitStack() as ctx:
        ctx.enter_context(mount.mount(45))
        ctx.enter_context(optics.camera())
        if mode=='steer':ctx.enter_context(patch.object(sim.gc,'approach',steer))
        elif mode=='late':
            class Later(sim.Sensors):
                def update(self,t,w,m,goal,trigger):
                    return super().update(t,w,m,goal,trigger and t>=30000)
            ctx.enter_context(patch.object(sim,'Sensors',Later))
        elif mode!='lens':raise ValueError('incorrect variant')
        yield

def one(job):
    dest,cam,mode,site,model,case=job
    with scenario(mode):
        record=routes.old.run((dest/'45',cam,site,'DW',model,case))
    row=dict(entry=record,calibration=optics.CAL,mode=mode)
    write(dest/f'{site}_{model}_{case}.json',row)
    return row

def main(data,source,cam,prior,prev,dest,mode,workers):
    maps,meta=routes.prepare(data,source,cam,prior)
    require(sha(prev/'SHA256SUMS')==OLD,'baseline')
    tasks=grid(mode,maps)
    require(len(tasks)==len(set(tasks)),'duplicate')
    dest.mkdir()
    write(dest/'冻结.json',dict(**meta,jobs=tasks,files=files(mode),mode=mode,previous=OLD,
        sensor=optics.CAL,extrinsic_deg=45,seed=871,range_mm=optics.FAR_MM,delay_ms=100))
    for case in sorted(set(x[-1] for x in tasks)):
        folder=dest/'45'/case/('normal' if case=='normal' else 'common')/'bounded'
        (folder/'DW/ramp').mkdir(parents=True)
        write(folder/'地图.json',maps)
    with ProcessPoolExecutor(workers) as pool:
        results=list(pool.map(one,[(dest,cam,mode,*t) for t in tasks]))
    write(dest/'运行.json',results)
if __name__=='__main__':main(*map(Path,sys.argv[1:7]),sys.argv[7],int(sys.argv[8]))
