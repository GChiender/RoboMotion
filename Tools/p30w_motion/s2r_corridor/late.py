"""Repeat obstacles later so the velocity-derived candidate has actually activated."""
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch
from concurrent.futures import ProcessPoolExecutor
import sys
import numpy as np
from s2r_drift.run import g,watch,sim,write,load,require,sha
from . import records,mount,ablation,routes,compare,relative
from s2r_dispatch.collate import csv_out


def run(job):
    dest,cam,site,condition,model=job
    class Later(sim.Sensors):
        def update(self,t,w,m,goal,trigger):
            return super().update(t,w,m,goal,trigger and t>=30000)
    with ExitStack() as stack:
        if model=='relative':stack.enter_context(patch.object(watch,'Bounded',relative.Relative))
        stack.enter_context(mount.mount(45))
        stack.enter_context(patch.object(sim,'Sensors',Later))
        return routes.old.run((dest/model,cam,site,'DW','sr9',condition))


def verify(job):
    base,maps,cam,entry,model=job
    with mount.mount(45):
        info,acks,resets=records.check((base/model,maps,cam,'持续检查',entry))
    f=base/model/entry['trial']/entry['row']['folder']
    log=load(f/load(f/'result.json')['name']/'review.json')
    require(log['start'] is None or log['start']>=30000,'early marker')
    with np.load(f/'monitor.npz') as z:
        cap=z['anchors'][80:,1]
    with np.load(f/load(f/'result.json')['name']/'trace.npz') as z:
        if info['imu_alarm'] is not None:
            require(not z['command'][info['imu_alarm']//20:].any(),'motion')
        active=abs(z['mit'][:,-4:,2]).max(1)
        armed=before=0
        if info['onset'] is not None:
            j=info['onset']//20
            armed=int(cap[j-1])
            before=int(np.count_nonzero(active[j-20:j]))
    if model=='relative':compare.input_check(f)
    info.update(method=model,crossing=log['start'],limited_before=armed,active_before=before)
    return info


def main(data,source,cam,prior,out):
    maps,meta=routes.prepare(data,source,cam,prior)
    jobs=[(site,condition,model) for site in ablation.FAULTS
          for condition in ('common','common_slow') for model in ('stock','relative')]
    out.mkdir()
    write(out/'冻结.json',dict(**meta,grid=jobs,design=sha(routes.TEST/'late.md'),
        script=sha(Path(__file__)),method=sha(Path(relative.__file__)),mount=45,start=30000))
    for _,c,name in jobs:
        folder=out/name/c/'common'/'bounded'
        (folder/'DW/ramp').mkdir(exist_ok=True,parents=True)
        if not (folder/'地图.json').exists():write(folder/'地图.json',maps)
    with ProcessPoolExecutor(12) as pool:
        entries=list(pool.map(run,[(out,cam,*k) for k in jobs]))
        write(out/'运行.json',entries)
        results=list(pool.map(verify,[(out,maps,cam,e,k[-1]) for e,k in zip(entries,jobs,strict=True)]))
    csv_out(out/'复核.csv',results)
    for r in results:print(r['site'],r['scenario'],r['method'],r['reason'],r['active_before'],r['lag_ms'],r['peak_mm'])
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
