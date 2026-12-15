"""Matched replay and extended camera timing in separate directories."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from unittest.mock import patch
from pathlib import Path
import sys
from s2r_horizon import trials as t
from s2r_mission.branch import m,sim,require
from s2r_async import route
from .experiment import PROBES,FAULT,paths
from . import reserve


def grid(maps):
    normal=[(s,'sr9','late','normal') for s in (*PROBES,*sorted(set(maps)-set(PROBES)))]
    return normal+[(s,'fit1','late','normal') for s in PROBES]+[
        (s,'sr9','late',c) for s in FAULT for c in ('common','common_slow')]


def run(job):
    o,dest,s,d,k,case=job
    arm=dest/k
    pose=[]
    calls=[]
    def observe(q,xy,h,permit):
        pose.append((q[0],q[1],sim.gc.heading(q),tuple(xy),h))
        return m.yaw.BASE(q,xy,h,permit)
    class Watch(reserve.Reserve):
        def apply(self,u,q,v,mit):
            if not pose:
                require(not calls and not u.any(),'only warmup')
                return mbase.apply(self,u,q,v,mit)
            require(len(pose)==1,'observation clock')
            self.observe(*pose.pop())
            calls.append(1)
            return super().apply(u,q,v,mit)
    mbase=m.watch.Bounded
    with ExitStack() as ctx:
        ctx.enter_context(m.scenario('lens'))
        if k=='late':
            ctx.enter_context(patch.object(sim.gc,'approach',observe))
            ctx.enter_context(patch.object(m.watch,'Bounded',Watch))
        rec=m.routes.old.run((arm/'45',o/t.CAM,s,'DW',d,case))
    record=dict(site=s,model=d,arm=k,case=case,entry=rec)
    m.write(arm/f'{s}_{d}_{case}.json',record)
    print('done',s,d,k,case,rec['row']['reason'],flush=True)
    return record


def main(o,dest,count):
    require(1<=count<=24,'workers')
    maps,_,_,_,meta=t.inputs(o)
    jobs=grid(maps)
    require(len(jobs)==len(set(jobs))==142,'schedules')
    dest.mkdir()
    m.write(dest/'地图.json',maps)
    for k,c in sorted(set((a,case) for s,d,a,case in jobs)):
        directory=paths(dest,c,k)
        (directory/'DW/ramp').mkdir(parents=True)
        m.write(directory/'地图.json',maps)
    m.write(dest/'计划.json',dict(schedules=jobs,source=m.sha(Path(__file__)),controller=m.sha(Path(reserve.__file__)),
            noise=meta['noise'],simulation_only=True))
    with ProcessPoolExecutor(count) as pool:
        results=list(pool.map(run,[(o,dest,*j) for j in jobs]))
    m.write(dest/'完成.json',results)
if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
