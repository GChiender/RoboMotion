"""Re-score with a separately reconstructed pair clock and the previous full physical checks."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
from functools import lru_cache
import numpy as np
import sys
from s2r_unified import check,long_check,resume_check,resume,audit,run
from s2r_unified.audit import save,require
from s2r_gapstudy.review import read
from s2r_camloop.timing import source
from .trial import PREV,JOBS,context,MS,schedule
@lru_cache(None)
def profile(name):
    require(name=='rx20','profile')
    rows=source()
    raw=np.array(rows[7:],dtype=np.int64)-rows[7][1]
    from s2r_recovery.simulate import CAM,route
    m=np.array([x['conversion_ns'] for x in route.original(CAM)[7:]],dtype=np.int64)
    table=np.c_[np.arange(7,len(rows)),raw[:,:2],raw[:,1]+45*MS,raw[:,1]+115*MS,m]
    require(np.array_equal(table,np.asarray(list(schedule(name).values()))),'clock reconstruction')
    return table

def grade(job):
    root,site,tag=job
    with context(site,tag),resume.settings(),patch.object(audit,'registration',run.registration),            patch.multiple(check,setup=resume_check.setup,periods=long_check.lagged,profile=profile):
        row,cross,stops=audit.score(root,site,tag)
    base=root/'试验'/tag/'4/ok'/site
    with np.load(next(base.rglob('async.npz'))) as z:
        times=z['updates'][30:]
        require(np.all(times[:,2]+20<=250),'overdue')
        k=np.flatnonzero(times[:,1]>5)[0]
        first=times[k]
        require(first[0]==120 and first[1]==6 and times[k-1,1]==5,'unexpected opening')
    old=next(r for r in read(PREV/'main/复跑/复跑.csv') if r['site']==site)
    require(old['shape_sha256']==row['shape_sha256'] and old['route_sha']==row['route_sha'],'layout')
    with np.load(base/row['source']) as z,np.load(PREV/'main/巡检/试验'/tag/'4/ok'/site/old['source']) as a:
        def when(name):
            n=min(len(z[name]),len(a[name]))
            diff=(z[name][:n]!=a[name][:n]).reshape(n,-1).any(axis=1)
            idx=np.flatnonzero(diff)
            return 20*int(idx[0]) if len(idx) else (n*20 if len(z[name])!=len(a[name]) else None)
        change=[when(x) for x in ('command','mit','plant')]
        require(np.array_equal(z['warm'],a['warm']),'warm')
    row.update(open_ms=int(first[0]),prior_end=int(old['end_ms']),prior_resume=int(old['resume_ms']),
        reference=old['trace'],prior_mm=old['home_mm'],vs_cmd=change[0],vs_mit=change[1],vs_state=change[2])
    return row,cross,stops
def gather(root,dest,sites=()):
    selected=[(root,s,k) for s,k in JOBS if not sites or s in sites]
    require(selected and (not sites or len(selected)==len(sites)),'jobs')
    with ProcessPoolExecutor(6) as pool:
        data=list(pool.map(grade,selected))
    dest.mkdir()
    for name,rows in [('执行',[r for r,c,v in data]),('横穿',[c for r,c,v in data if c]),('到站',[w for _,_,vs in data for w in vs])]:
        if rows:save(dest,name,rows)
        print(name,len(rows),flush=True)
if __name__=='__main__':gather(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3:])
