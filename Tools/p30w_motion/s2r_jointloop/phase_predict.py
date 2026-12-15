"""Prospective dynamics + separate causal output baselines. No real-state injection."""
from pathlib import Path
import sys,json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from .phase import (BASE,TRAIN,TEST,MS,WHEELS,part,frequency,evaluate,sha,write,require)

GUARD=1_450_000
KINDS=('dc','wave','blend')


def triggers(t,tc,u):
    """Read only requested yaw strictly older than the same 1450 us guard as the policy."""
    require(np.all(np.diff(t)>0) and np.all(np.diff(tc)>0) and not u[:,:2].any(),'commands')
    key=[];ages=[]
    i=0;sign=0;fast=False;start=0
    for now in t:
        while i<len(tc) and tc[i]<now-GUARD:
            yaw=u[i,2]
            if np.sign(yaw)!=sign:
                sign=np.sign(yaw)
                start=tc[i]
                fast=False
            fast=fast or abs(yaw)>=.5
            i+=1
        key.append(('fast_' if fast else 'slow_')+('L' if sign>0 else 'R') if sign else '')
        ages.append(float((now-start)*1e-9) if sign else 0.)
    return np.array(key),np.array(ages)


def basis(t,hz):
    a=2*np.pi*t*hz
    return np.stack([np.ones_like(a),np.sin(a),np.cos(a),np.sin(2*a),np.cos(2*a)],axis=1)


def template(t,signal):
    hz=frequency(signal[:,WHEELS])
    coef=np.linalg.lstsq(basis(t,hz),signal,rcond=None)[0]
    return dict(hz=hz,coef=coef.tolist(),n=len(t))


def forecast(bank,t,tc,u,prior):
    """Blend toward a training template after a sustained request. Fallback on release is immediate."""
    kind,age=triggers(t,tc,u)
    result={k:prior.copy() for k in KINDS}
    for k,config in bank.items():
        ix=kind==k
        if not ix.any():continue
        alpha=np.clip((age[ix]-.4)/.6,0.,1.)[:,None]
        beta=np.asarray(config['coef'])
        wave=basis(age[ix],config['hz'])@beta
        result['wave'][ix]+=alpha*(wave-prior[ix])
        result['dc'][ix]+=alpha*(beta[0]-prior[ix])
        result['blend'][ix]+=.5*alpha*(wave-prior[ix])
    return result


def job(spec):
    inputs,n,params,key,base=spec
    res=evaluate(inputs,n,params,base/(n+'_'+key+'.npz'))
    print(n,key,*[round(res[z],4) for z in ('leg','wheel','yaw','gyro','tilt')],res['passed'],flush=True)
    return dict(model=key,**res)


def fit_bank(folder,rows):
    require({r['source'] for r in rows}==set(TRAIN),'training groups')
    bank={}
    for row in rows:
        if row['model']!='sr9':continue
        name=row['source']
        z=dict(np.load(folder/row['file']))
        kind,age=triggers(z['board'],z['cmd_t'],z['se2'])
        for edge in z['edges']:
            sel=part(z['board'],edge)
            values=np.unique(kind[sel])
            require(len(values)==1 and values[0] and values[0] not in bank,'regime')
            key=str(values[0])
            fit=template(age[sel],z['actual'][sel])
            bank[key]=dict(fit,source=name,reference=row['sha256'])
    require(set(bank)=={'fast_L','fast_R','slow_L','slow_R'},'bank')
    return bank


def spec(candidate):
    require(candidate==[1.,.09,0.,-.02,.59],'check selected model before ablations')
    return dict(sr9=BASE,selected=tuple(candidate),inertia_only=(1.,0.,0.,-.02,.59),
                drag_only=(1.,.09,0.,0.,.59),half=(1.,.09,0.,-.01,.59),
                reversed=(1.,.09,0.,.02,.59))


def run(inputs,search,out):
    out.mkdir()
    frozen=json.loads((search/'frozen.json').read_text())
    prior=json.loads((search/'design.json').read_text())
    require(prior['script']==sha(Path(__file__).with_name('phase.py')) and
            frozen['plan']==sha(search/'design.json'),'changed search')
    plan=spec(frozen['candidate']['params'])
    tasks=lambda ds:[(inputs,n,p,k,out) for n in ds for k,p in plan.items()]
    write(out/'design.json',dict(models=plan,source=sha(search/'frozen.json'),
        code=sha(Path(__file__)),training=TRAIN,evaluation=TEST,guard_ns=GUARD))
    with ProcessPoolExecutor(max_workers=5) as pool:
        training=list(pool.map(job,tasks(TRAIN)))
        write(out/'train.json',training)
        bank=fit_bank(out,training)
        write(out/'bank.json',dict(train=sha(out/'train.json'),design=sha(out/'design.json'),models=bank))
        freeze=sha(out/'bank.json')
        print('FROZEN',freeze,flush=True)
        checks=list(pool.map(job,tasks(TEST)))
    require(freeze==sha(out/'bank.json'),'changed template')
    write(out/'checks.json',dict(frozen=freeze,results=checks))
    bank=json.loads((out/'bank.json').read_text())['models']
    for r in training+checks:
        if r['model']=='sr9':
            z=dict(np.load(out/r['file']))
            v=forecast(bank,z['board'],z['cmd_t'],z['se2'],z['predict'])
            with (out/(r['source']+'_output.npz')).open('xb') as f:
                np.savez_compressed(f,t=z['board'],**v)


if __name__=='__main__':
    *src,search,out=map(Path,sys.argv[1:])
    run(tuple(src),search,out)
