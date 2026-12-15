"""Offline SR9 simulations with a causal wheel observation calibration and fixed blend."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import sys,json,hashlib
import numpy as np
from s2r_coasting import brake_sim as base
from s2r_coasting.blend import Blend
from s2r_coasting.change_roll import archived
from s2r_coasting.brake_sim import phase,require,sha,DEV,CHECK
from .phase_math import BRANCHES,origin,CAP,MS,gate

HERE=Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_lookahead/phase'


def initialize(key,raw,args):
    ids=[list(raw['joint_names']).index(x) for x in args['names'][-4:]]
    t=raw['send_ns']
    start=args['t'][0]
    return [dict(series=key,axis=raw['joint_names'][j],start_ns=int(start),
                 **origin(t,raw['q'][:,j],raw['dq'][:,j],start)) for j in ids]


def run(job):
    out,key,args,initial,branch=job
    original=phase.independent
    obs=[]
    def instrument(*a,**kw):
        r=original(*a,**kw)
        feed=r.actor.feed
        command=feed.action
        mix=Blend(12)
        enabled=branch.endswith('B')
        live=False
        cap=False
        pick={'historyB':'history','gateB':'history','sr9B':'sr9'}.get(branch,branch)
        shift=(np.zeros(4) if pick=='sr9' else
               np.array([row[pick] for row in initial])-r.pos[12:])
        def step(walking,w,down,q,v,cmd,past=None):
            nonlocal live,cap
            live=bool(live or walking)
            pos=q[12:]+shift if live else q[12:]
            if live and pick!='sr9' and branch!='gateB':
                q=q.copy()
                q[12:]=pos
            raw=command(walking,w,down,q,v,cmd,past)
            cap=bool(not walking and (cap or np.max(abs(pos))>=CAP))
            new=mix.update(not walking,cap,raw[:12,0])
            applied=enabled and mix.last is not None and mix.t>0
            obs.append((len(r.targets),pos.copy(),raw[:12,0].copy(),int(applied),q[12:].copy()))
            if applied:
                raw=raw.copy()
                raw[:12,0]=new
            return raw
        feed.action=step
        return r
    with patch.object(base,'HERE',HERE),patch.object(phase,'independent',instrument):
        z=base.integrate(**args,slot=0,ordinal=0)
    index,pos,raw,changed,hold=map(np.asarray,zip(*obs))
    z.update(index=index,q_gate=pos,q_hold=hold,raw_leg=raw,applied=changed)
    ref=archived(key+'_0_0.npz')
    for k in ('t','tick','switch'):np.testing.assert_array_equal(z[k],ref[k])
    for k,time in [('x','t'),('mit','tick')]:
        before=z[time]<z['switch'][0] if branch!='sr9' else np.ones(len(z[time]),bool)
        np.testing.assert_array_equal(z[k][before],ref[k][before])
    with (out/f'{key}_{branch}.npz').open('xb') as f:np.savez_compressed(f,**z)
    print(key,branch,int(sum(changed)),flush=True)


def group(out,keys):
    jobs=[]
    data=[]
    for key,raw,args,mode in base.read(keys):
        initial=initialize(key,raw,args)
        data.extend(initial)
        jobs.extend((out,key,args,initial,b) for b in BRANCHES)
    with ProcessPoolExecutor(max_workers=3) as pool:list(pool.map(run,jobs))
    return data


def digest(out,keys):
    return {f.name:sha(f) for key in keys for f in sorted(out.glob(key+'_*.npz'))}


def store(p,record):
    with p.open('x') as f:json.dump(record,f,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)


def main(out):
    out.mkdir()
    c=group(out,DEV)
    store(out/'C.json',dict(branches=BRANCHES,initial=c,sha=digest(out,DEV),
                locked=dict(lookback_ms=30000,cap=CAP,delay=12,hip=.2,method='history')))
    d=group(out,CHECK)
    store(out/'D.json',dict(branches=BRANCHES,initial=d,sha=digest(out,CHECK),prior=sha(out/'C.json')))


if __name__=='__main__':main(Path(sys.argv[1]))
