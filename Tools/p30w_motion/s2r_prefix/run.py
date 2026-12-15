"""Initialize from pre-start observations once, then run closed-loop SR9 without feedback from log."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch
import sys, json, hashlib
import numpy as np
import mujoco as mj
from s2r_coasting import brake_sim as base
from s2r_coasting.brake_sim import phase,sha,require,DEV,CHECK,MS
from s2r_sweep import seeded
from s2r_coast.load_contact import points,jac,wheel_ids
from s2r_lookahead import phase_roll,last_roll
from s2r_contact.policy import prior
from s2r import yaw
from . import initial,past
from .context import HERE,load,write
ARMS=('sr9','history','wheel','pose','memory','full','rolling')

def inputs(key,raw,args):
    start=int(args['t'][0])
    data=initial.prefix(raw,start)
    names=args['names']
    order=[list(data['joint_names']).index(n) for n in names]
    ctx=dict(names=names,t=np.array([start],dtype=np.int64))
    p=past.reconstruct(data,ctx)
    phase0=phase_roll.initialize(key,data,ctx)
    p.update(joint_ns=int(data['send_ns'][-1]),imu_ns=int(data['raw_imu_send_ns'][-1]),
             pos=data['q'][-1,order],vel=data['dq'][-1,order],imu0=data['raw_imu'][-1,:10],
             wheels=np.array([v['history'] for v in phase0]))
    return p

def install(r,p,branch):
    w=r.world
    m,d=w.model,w.data
    axes=p['names']
    require(tuple(r.actor.driver.walk.names)==axes and branch in ARMS,'definition')
    if branch in ('pose','full','rolling'):
        d.qpos[w.qi[:12]]=p['pos'][:12]
        d.qvel[w.vi]=p['vel']
        ori=yaw(d.qpos[[4,5,6,3]][None])[0]
        d.qpos[3:7]=seeded.tilt(p['imu0'][6:10],ori)
        d.qvel[:3]=0.
        d.qvel[3:6]=p['imu0'][3:6]
        d.qpos[2]-=seeded.clearance(m,d,axes).min()
        d.qacc_warmstart[:]=0.
        mj.mj_forward(m,d)
        if branch=='rolling':
            ids=wheel_ids(m,axes)
            _,edge=points(m,d,ids)
            v=jac(m,d,ids,edge)@d.qvel
            d.qvel[:2]=-np.mean(v[:,:2],axis=0)
            mj.mj_forward(m,d)
        r.pos=d.qpos[w.qi]
        r.vel=d.qvel[w.vi]
        r.omega=d.qvel[3:6].copy()
        r.down=w.gravity()
        require(abs(seeded.clearance(m,d,axes).min())<1e-8,'support')
    if branch in ('memory','full','rolling'):past.prime(r,p)
    feed=r.actor.feed
    send=feed.action
    offset=p['wheels']-r.pos[12:]
    live=False
    used=[]
    def act(walk,omega,down,q,v,cmd,old=None):
        nonlocal live
        live=live or bool(walk)
        q=q.copy()
        if branch!='sr9' and (branch!='history' or live):
            q[12:]+=offset
        used.append(q)
        return send(walk,omega,down,q,v,cmd,old)
    feed.action=act
    return used,seeded.clearance(m,d,axes),offset

def run(task):
    out,key,branch,args,p=task
    records=[]
    original=phase.independent
    def setup(*values):
        r=original(*values)
        records.append((r,*install(r,p,branch)))
        return r
    with patch.object(base,'HERE',HERE),patch.object(phase,'independent',setup):
        z=base.integrate(**args,slot=0,ordinal=0)
    (r,observed,gaps,offset),=records
    z.update(index=np.flatnonzero(r.fire),observed_q=np.array(observed),gaps=gaps,offset=offset,
             shaped=r.shaped,walk=r.walking,log=np.array(r.log),delay=r.delay)
    require(len(observed)==len(z['index']),'actor count')
    old=last_roll.OLD/(key+('_sr9.npz' if branch=='sr9' else '_history.npz'))
    require(sha(last_roll.OLD/'回执.json')==last_roll.PIN and
            sha(old)==load(last_roll.OLD/'回执.json')['sha'][old.name],'immutable baseline')
    with np.load(old) as src:
        fields=['t','tick','index','switch','axes']
        if branch in ('sr9','history'):fields+=['x','mit','vxy','loads_N']
        for field in fields:np.testing.assert_array_equal(z[field],src[field])
    dest=out/(key+'_'+branch+'.npz')
    with dest.open('xb') as f:np.savez_compressed(f,**z)
    print(key,branch,len(z['t']),np.round(z['vxy'][0],5),sha(dest)[:10],flush=True)
    return dest.name,sha(dest)

def pins():
    src=Path(__file__).parent
    return {p.name:sha(p) for p in [HERE/'plan.md',*[src/k for k in ('run.py','initial.py','past.py')],
              *[Path(mod.__file__) for mod in (phase,base,phase_roll,seeded,prior)]]}

def group(out,keys,arms,n):
    tasks=[]
    record={}
    for key,raw,args,label in base.read(keys):
        p=inputs(key,raw,args)
        f=out/(key+'_seed.npz')
        with f.open('xb') as fd:np.savez_compressed(fd,**p)
        record[f.name]=sha(f)
        tasks.extend((out,key,b,args,p) for b in arms)
    with ProcessPoolExecutor(n) as pool:record.update(dict(pool.map(run,tasks)))
    return record

def execute(out,n):
    out.mkdir()
    meta=dict(pins=pins(),arms=ARMS,model=prior.HASHES,lag_us=base.old.LAG,inputs=base.LOCK,step_us=500)
    write(out/'方案.json',meta)
    rec=group(out,DEV,ARMS,n)
    write(out/'开发.json',dict(sha=rec,plan=sha(out/'方案.json')))
    require(pins()==meta['pins'],'source drift')
    current=group(out,CHECK,ARMS,n)
    require(pins()==meta['pins'],'source drift')
    write(out/'复核.json',dict(sha=current,dev=sha(out/'开发.json')))

if __name__=='__main__':execute(Path(sys.argv[1]),int(sys.argv[2]))
