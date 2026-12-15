"""Standalone, offline comparison of veto timing, recorded drift and per-layout missions."""
from pathlib import Path
import sys,json,csv
import numpy as np
from .catalog import MOTION,sha,require

def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def curves(src):
    out={}
    for a in read(src/'全量复核/任务.csv'):
        if a['method'] not in ('restamp','cofreeze') or a['digits']=='3':continue
        base='冻结' if a['digits']=='0' else '恢复/4'
        p=src/base/a['method']/'45/common/common/bounded/DW/ramp'/(a['site']+'_'+a['model']+'_hybrid_normal')
        trace=p/json.loads((p/'result.json').read_text())['name']/'trace.npz'
        require(sha(trace)==a['trace'] and sha(p/'witness.npz')==a['proof'],'case')
        at=int(a['onset'])
        with np.load(trace) as t,np.load(p/'witness.npz') as w:
            q=np.vstack([t['warm'][-1],t['plant'][:,:13]])[at//20:,:2]
            delta=np.linalg.norm(q-q[0],axis=1)*1e3
            check=w['checks'][159+at//20:,4]
            require(len(delta)==len(check),'ticks')
            alarm=int(a['veto_ms'])-at if a['veto_ms'] else None
            vals=[None if n<0 or (alarm is not None and 20*i>alarm) else round(n*1000,4) for i,n in enumerate(check)]
        tag='_'.join(a[k] for k in ['site','model','method','digits'])
        out[tag]=dict(d=delta.round(4).tolist(),r=vals,release=int(a['old_release'])-at,veto=alarm,
           ok=int(a['prevented']),cause=a['reason'],issued=int(a['nonzero']))
    require(len(out)==16,'cases')
    return out

def write(root,path):
    src=root/MOTION
    info=dict(runs=curves(src),sites=read(src/'逐环境.csv'))
    text=Path(__file__).with_name('viewer.html').read_text()
    data=json.dumps(info,ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('<',r'\u003c')
    with path.open('x') as f:f.write(text.replace('/*DATA*/',data))
if __name__=='__main__':write(*map(Path,sys.argv[1:]))
