"""Separate a hypothesized motor velocity observation filter from physical torque feedback."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch
import sys,csv
import numpy as np
from s2r_pivot import free
from s2r_pivot.free import DEV,CHECK,phase,base,prior,sha,require
from . import roll,params
from .context import HERE,write,load
ARMS=('raw','leg','wheel','both')
MODELS=(0,9,24)
COEFF=HERE.parent/'drive/正式/系数.csv'
PIN='bc278b3cddda05fece68db900d5fc2682539c342f5873729799b449495d281b4'

def smooth(last,now,a):
    return (now+a*last)/(1+a)

def constants(arm):
    require(sha(COEFF)==PIN and arm in ARMS,'C measurement')
    with COEFF.open(encoding='utf-8-sig') as f:
        val={r['group_id']:float(r['h_per_g']) for r in csv.DictReader(f) if r['omitted']=='all'}
    return np.repeat([val[g] if arm in (g,'both') else 0 for g in ('leg','wheel')],[12,4])

def hook(r,coef):
    advance=r._advance
    send=r.actor.step
    filtered=last=r.vel.copy()
    sampled=last
    reported=filtered
    tick=0
    calls=[]
    def step(mit,n):
        nonlocal tick,last,filtered,sampled,reported
        while n:
            length=min(n,(2-tick)%4+1)
            advance(mit,length)
            tick+=length
            n-=length
            if tick%4==3 and tick>3:
                last=r.data.qvel[r.vi]
                filtered=smooth(filtered,last,coef)
                if tick%20==19:sampled,reported=last,filtered
    def policy(w,g,q,v,cmd):
        require(np.array_equal(v,sampled) and tick%20==3,'feedback alignment')
        calls.append(np.r_[tick,sampled,reported])
        return send(w,g,q,reported.copy(),cmd)
    r._advance=step
    r.actor.step=policy
    return calls

def run(job):
    out,key,args,seed,i,arm=job
    original=phase.independent
    alter=phase.alter
    trace=[]
    def prepare(m,p):
        alter(m,p)
        if m.opt.timestep==.0005:
            roll.attach(m,[m.joint(k).dofadr[0] for k in args['names']],params.GRID[i])
    def start(*v):
        r=original(*v)
        prior.install(r,seed,'full')
        trace.append(hook(r,constants(arm)))
        return r
    with patch.object(base,'HERE',HERE),patch.object(phase,'independent',start),patch.object(phase,'alter',prepare):
        z=base.integrate(**args,slot=0,ordinal=0)
    if arm=='raw':
        with np.load(out.parent/'整段'/f'{key}_{i:02d}.npz') as ref:
            for k in z:np.testing.assert_array_equal(z[k],ref[k])
    z['sensor']=np.asarray(trace[0])
    path=out/f'{key}_{i:02d}_{arm}.npz'
    with path.open('xb') as f:np.savez_compressed(f,**z)
    print(key,i,arm,sha(path)[:10],flush=True)
    return path.name,sha(path)

def pins(root):
    locked=[root/d/'冻结.json' for d in ('整段','短窗')]
    require([load(f)['choice'] for f in locked]==list(MODELS[1:]),'models')
    return dict(plan=sha(HERE/'速度计划.md'),code=sha(Path(__file__)),coeff=sha(COEFF),
        prior=roll.pins(),models=[sha(f) for f in locked],arms=list(ARMS))

def main(out,n):
    out.mkdir()
    meta=pins(out.parent)
    write(out/'设计.json',meta)
    for keys,group,previous in [(DEV,'C','设计'),(CHECK,'D','C')]:
        jobs=[]
        for key,raw,args,_ in free.source(keys):
            seed=prior.inputs('D1' if key=='D12' else key,raw,args)
            jobs.extend((out,key,args,seed,i,arm) for i in MODELS for arm in ARMS)
        with ProcessPoolExecutor(n) as pool:done=dict(pool.map(run,jobs))
        require(pins(out.parent)==meta,'pins')
        write(out/(group+'.json'),dict(previous=sha(out/(previous+'.json')),files=done))

if __name__=='__main__':main(Path(sys.argv[1]),int(sys.argv[2]))
