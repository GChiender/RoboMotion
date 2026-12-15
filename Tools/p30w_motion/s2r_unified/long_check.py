"""Independent periodic suffix reconstruction. Report replay-only checks separately."""
from contextlib import contextmanager
from unittest.mock import patch
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys
import numpy as np
from . import audit,check,run,long
from .audit import require,save

base_periods=check.periods
base_setup=check.setup
def lagged(frames):
    out=base_periods(frames)
    for k in range(4,9):
        equal=(frames[:-k]==frames[k:]).all(axis=2)
        target=out[k+2:]
        target[(target==0)&equal[2:]&equal[1:-1]&equal[:-2]]=k
    return out

def setup(site,tag):
    require(tag in ('four','seven'),'unregistered cycle')
    r,a,b,mask,l=base_setup(site,'odd')
    return r,a,b,mask,l[:4] if tag=='four' else l

def score(base,site,tag):
    if tag not in ('four','seven'):return audit.score(base,site,tag)
    with long.scope(),patch.object(audit,'registration',run.registration),\
        patch.multiple(check,setup=setup,periods=lagged):
        return audit.score(base,site,tag)

def verify(entry):
    base,s,k=entry
    try:
        row,zone,visits=score(*entry)
        extra=None
        if k in ('clear','clean'):
            folder=base/'试验'/k/'4/ok'/s
            with np.load(next(folder.rglob('*-rgb.npz'))) as f:
                a=f['rgb'].reshape(-1,2,54*96*3)[:row['checked']]
            m=lagged(a)
            with np.load(folder/'单穿/unified.npz') as f:g=f['received']
            extra=dict(site=s,profile=k,checked=len(a),long_before=int((m[g[:,10]==0]>3).any(axis=1).sum()),
                long_after=int((m[g[:,10]==1]>3).any(axis=1).sum()),control_complete=row['complete'])
        return row,zone,visits,extra
    except Exception as exc:raise ValueError((s,k)) from exc

def combine(root,records):
    groups={'执行':[r for r,c,v,e in records],'到站':[p for r,c,v,e in records for p in v],
            '横穿':[c for r,c,v,e in records if c],'静止复核':[e for r,c,v,e in records if e]}
    root.mkdir()
    for name,rows in groups.items():
        if rows:save(root,name,rows)
        print(name,len(rows),flush=True)

JOBS=run.JOBS+long.JOBS

def gather(root,dest,workers=10):
    with ProcessPoolExecutor(workers) as pool:
        records=list(pool.map(verify,[(root,*job) for job in JOBS]))
    combine(dest,records)

if __name__=='__main__':gather(*map(Path,sys.argv[1:]))
