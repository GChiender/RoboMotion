"""Precomputed later appearances. No triggers based on ground truth or control state."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch
import sys
import numpy as np
from . import missions, evaluate
from .missions import runs,run,e,require,sha,HERE
from .evaluate import load,csv_out

MS=14000
SHIFT={'matched':2800,'later6':3400,'later12':4000}
BAYS={'match':1.,'deeper':.8}


def design(arm):
    require(arm in BAYS,'bay')
    cfg,model=missions.design('watch')
    home=[BAYS[arm],4.]
    cfg.update(home=home,horizon=MS,branch=arm)
    cfg['watch_files'].update({p.name:sha(p) for p in (Path(__file__),HERE/'对时计划.md')})
    for s in run.SITES:
        cfg['maps'][s]['start']=home
        old=cfg['conditions']['delayed'][s]
        for k,delta in SHIFT.items():
            cfg['conditions'].setdefault(k,{})[s]=dict(old,condition=k,start=old['start']+delta)
            require(old['at']+old['start']+delta+3980<=MS,'end')
    cfg['jobs']=[[s,k,'lookout'] for k in SHIFT for s in run.SITES]
    return cfg,model


def simulate(out,n,arm,spec):
    experiment=design(arm)
    with patch.object(runs,'design',lambda:experiment),patch.object(runs,'job',missions.job),patch.object(runs.world,'MS',MS):
        runs.launch(out,n,[[*spec,'lookout']] if spec else None)


def check(item):
    root,cfg,model,key,rec,arm=item
    with patch.object(runs.world,'MS',MS):
        groups=evaluate.one((root,cfg,model,key,rec,'watch'))
    r,=groups[0]
    r['source']=arm+'/'+r['source'].split('/',1)[1]
    with np.load(root.parent/r['source']) as z:
        i=np.flatnonzero(z['requested'].any(axis=1))
        r['request_ms']=int(i[0]*20) if len(i) else None
    require(r['first_ms']==r['request_ms']==3000,'onset')
    for g in groups:
        for v in g:v.update(branch=arm)
    return groups


def summarize(root,out,n):
    jobs=[]
    for arm in BAYS:
        cfg,model=design(arm)
        p=root/arm
        require(cfg==load(p/'设计.json'),'frozen phase')
        jobs.extend((p,cfg,model,k,r,arm) for k,r in zip(cfg['jobs'],load(p/'回执.json'),strict=True))
    with ProcessPoolExecutor(n) as pool:rows=list(pool.map(check,jobs))
    out.mkdir()
    table,steps,photos,ticks=[[r for group in gs for r in group] for gs in zip(*rows,strict=True)]
    require(len(table)==48 and len(photos)==sum(r['signed'] for r in table),'counts')
    src={r['site']:r for r in run.read(root/'核验/任务.csv') if r['kind']=='delayed' and r['branch']=='control'}
    compare=[]
    for r in table:
        s=r['site']
        base=src[s]
        f=root/base['source']
        with np.load(f) as z:
            at=int(np.flatnonzero(z['requested'].any(axis=1))[0]*20)
        d=int(r['appearance_ms'])-int(base['appearance_ms'])-r['request_ms']+at
        require(at==int(base['first_ms'])==200 and d==SHIFT[r['kind']]-2800 and sha(f)==base['trace'],'pair')
        compare.append(dict(site=s,branch=r['branch'],kind=r['kind'],phase_ms=d,old=base['trace'],new=r['trace'],
             base_gap=base['gap_mm'],gap=r['gap_mm'],base_ms=base['overlap_ms'],overlap=r['overlap_ms'],
             reason=r['reason'],passed=r['passed'],t0=at,t1=r['request_ms'],duration=r['end_ms']))
    for name,items in [('任务',table),('签收',steps),('点检',photos),('时序',ticks),('配对',compare)]:
        csv_out(out/(name+'.csv'),items)
        print(name,len(items))


if __name__=='__main__':
    arm,root,n,*spec=sys.argv[1:]
    if arm=='check':summarize(Path(root),Path(spec[0]),int(n))
    else:simulate(Path(root),int(n),arm,spec)
