"""Supplemental simulated trials. No check is applied after the fact to claim a prevention."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys
from unittest.mock import patch
import numpy as np
from . import trials,window,fixture
from .trials import m

def files():
    return {**trials.files(),**{str(p.relative_to(m.g.ROOT)):m.sha(p) for p in [
        Path(__file__),Path(window.__file__),trials.PLAN.with_name('window.md')]}}

def grid():
    return [t for t in trials.grid('fault') if t[-1] in ('cofreeze','restamp')]+trials.grid('clean')

def run(job):
    dest,maps,cam,dig,s,d,v=job
    out=dest/str(dig)
    extra=window.Pending(dig)
    checks=[]
    pending=None
    class Meter(m.sim.Sensors):
        def update(self,t,w,monitor,goal,trigger):
            nonlocal pending
            pending=(monitor.blocked,monitor.since)
            return super().update(t,w,monitor,goal,trigger)
    class Evidence(fixture.Capture):
        def tick(self,t,xy,pose,start):
            reason=super().tick(t,xy,pose,start)
            active,since=pending
            veto=extra.step(t,xy,active,since)
            checks.append([t,*xy,int(active),since if since is not None else -1,
                int(extra.checked),int(veto is not None)])
            return reason or ('window_'+veto if veto else None)
        def save(self,dest):
            super().save(dest)
            with dest.with_name('window.npz').open('xb') as f:np.savez_compressed(f,checks=checks)
    with patch.object(m.sim,'Sensors',Meter),patch.object(fixture,'Capture',Evidence):
        data=trials.run((out,maps,cam,s,d,v))
    r=data['entry']
    p=out/v/'45'/r['trial']/r['row']['folder']/'window.npz'
    return dict(data=data,digits=dig,proof=m.sha(p),veto=extra.fault,when=next((a[0] for a in checks if a[-1]),None))

def main(data,src,cam,prior,base,out,n):
    maps,meta=trials.inputs(data,src,cam,prior,base)
    jobs=[(dig,*a) for dig in [3,4] for a in grid()]
    out.mkdir()
    m.write(out/'冻结.json',dict(**meta,jobs=jobs,code=files(),frozen_world=m.files('late'),previous=trials.PRIOR))
    for dig,_,_,method in jobs:
        case='normal' if method=='clean' else 'common'
        p=out/str(dig)/method/'45'/case/case/'bounded'
        if not p.exists():
            (p/'DW/ramp').mkdir(parents=True)
            m.write(p/'地图.json',maps)
    with ProcessPoolExecutor(n) as pool:rows=list(pool.map(run,[(out,maps,cam,*k) for k in jobs]))
    m.write(out/'运行.json',rows)

if __name__=='__main__':main(*map(Path,sys.argv[1:7]),int(sys.argv[7]))
