"""Calibrate on left runs, lock model and then test without adopting the result."""
import json,sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
import numpy as np
from .roll import HERE,OLD,PIN,prepare,real,require,sha,predict,lat,MS,sim,src
from .parameters import GRID,LEFT,RIGHT,choose,screen
from .evaluate import clip,verify

FIXED=('SR9','no_hold','gain485','rotor010','mu55','mu85','tc3','tc8','loss050_std','loss050_firm')
TURN=('D12','C184')
METRICS=('leg','wheel','gyro','yaw_deg','tilt_deg')

def pins():
    files=[HERE/'plan.md',OLD/'SHA256SUMS']+[Path(__file__).with_name(n+'.py') for n in ['roll','parameters','run','evaluate']]
    return {p.name:sha(p) for p in files}

def worker(job):
    k,arm=job
    batch=clip(k,arm,INPUTS)
    r,=batch['评估']
    print(k,arm,r['valid'],r['error_ms'],r['axis_mae'],flush=True)
    return batch

def matrix(out,names,arms,n):
    out.mkdir()
    results={}
    with ProcessPoolExecutor(n) as pool:
        for trial in pool.map(worker,[(k,c) for k in names for c in arms]):
            for field,rows in trial.items():results.setdefault(field,[]).extend(rows)
    for field,rows in results.items():real.table(out/(field+'.csv'),rows)
    return results['评估']

def train(out,n):
    global INPUTS
    INPUTS=prepare()
    initial=pins()
    rows=matrix(out/'左移',LEFT,list(GRID),n)
    selected,scores=choose(rows,list(GRID))
    real.table(out/'选择.csv',scores)
    require(initial==pins(),'changed during run')
    real.save(out/'冻结.json',dict(inputs=initial,source=INPUTS[-1],grid=list(map(asdict,GRID.values())),
        selected=selected,fit_sha=sha(out/'左移/评估.csv'),scores=sha(out/'选择.csv'),
        new_comparisons=[*RIGHT,*TURN],device=False,independent=False,urdf=src.SHA))
    print('LOCKED',selected,flush=True)

def lock(out):
    spec=json.loads((out/'冻结.json').read_text())
    rows=real.load_rows(out/'左移/评估.csv')
    for r in rows:
        require(r['valid'] in ('True','False'),'row')
        r['valid']=r['valid']=='True'
        for name in ('group_mae','axis_mae','first_rms'):
            r[name]=float(r[name]) if r[name] else None
    best,_=choose(rows,list(GRID))
    require(spec['selected']==best and spec['inputs']==pins() and spec['fit_sha']==sha(out/'左移/评估.csv')
      and spec['grid']==list(map(asdict,GRID.values())) and spec['scores']==sha(out/'选择.csv') and
      spec['source']==INPUTS[-1] and spec['urdf']==src.SHA,'selection')
    return best

def transfer(job):
    k,arm=job
    raw,a,z,signals,prev=predict(k,arm,None)
    axes=[]
    result=lat.turn_score.whole(dict(clip=k,arm=arm),z,raw,a,axes)
    if arm=='SR9':verify(k,result)
    result.update(previous=prev,physics_steps=len(z['history']),load_sha=real.fingerprint(signals),
        cmd_sha=real.fingerprint(raw['cmd_t'],raw['cmd']))
    print(k,arm,result['wheel_rmse'],result['yaw_rmse_deg'],flush=True)
    return result,axes

def test(out,n):
    global INPUTS
    INPUTS=prepare()
    best=lock(out)
    arms=tuple(dict.fromkeys([*FIXED,best]))
    matrix(out/'右移',RIGHT,arms,n)
    results=[];axes=[]
    with ProcessPoolExecutor(min(n,6)) as pool:
        for r,detail in pool.map(transfer,[(k,arm) for k in TURN for arm in ('SR9',best)]):
            results.append(r);axes+=detail
    real.table(out/'转向.csv',results)
    real.table(out/'转向逐轴.csv',axes)
    require(lock(out)==best,'lock changed')
    print('CHECKED',best,flush=True)

if __name__=='__main__':
    mode,path,workers=sys.argv[1:]
    dest=Path(path)
    require(1<=int(workers)<=16,'worker count')
    if mode in ('train','all'):
        dest.mkdir()
        train(dest,int(workers))
    if mode in ('test','all'):test(dest,int(workers))
    require(mode in ('all','train','test'),'unknown mode')
