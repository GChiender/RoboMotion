"""Relative to the archived SR9 prefix clock. MuJoCo receives only SE2, never real outputs."""
from pathlib import Path
import hashlib,json,sys
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import numpy as np
import mujoco as mj
from s2r_sweep import clock_review as old
from s2r_passage.ground_raw import (FILES,INPUT,D,PINS,TASK,require,sha,source,baseline,labels,MS)
from s2r_passage.ground_sim import record
from s2r_coast.load_contact import wheel_ids
from s2r_jointloop import phase
from s2r_contact import policy_clock
from .brake_math import GRID,DEV,CHECK,force,switch_slots

HERE=Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_coasting/brake'
RECEIPT=old.HERE/'正式/回执.json'
LOCK='50e7917e927425219795a23a47d04e32dda5541c9f53deda1a5990754a3e6b17'
CONTEXT={}


def read(keys):
    require(tuple(keys) in (DEV,CHECK) and sha(RECEIPT)==LOCK,'split')
    meta=D/'原厂策略闭环/跨速接触01/跨速积分/design.json'
    require(sha(meta)==PINS[meta] and json.loads(meta.read_text())['lag']==old.LAG,'clock')
    cache={}
    for key in keys:
        s='D' if key in CHECK else key
        if s not in cache:cache[s]=source(s)
        raw=cache[s]
        z=baseline(key,raw)
        f=TASK/'正式'/(key+'.npz')
        require(sha(f)==old.EXT[key],'previous rollout')
        with np.load(f) as prev:grid=prev['board']
        info,offsets,_=old.locate(key,raw,z,grid)
        mode=info['locked']
        t=grid+offsets[mode]
        ix=list(z['axis_names'])
        require(all(n.endswith('_foot_joint') for n in ix[-4:]),'wheel ordering')
        cmd=dict(cmd=raw['cmd'],cmd_board_ns=raw['cmd_t'])
        yield key,raw,dict(cmd=cmd,t=t,params=z['params'],names=ix),mode


def contacts(model,data,vi,lookup):
    """Speed of loaded contact points before advancing one step, in world coordinates."""
    load=np.zeros(4)
    sq=np.zeros(4)
    jp=np.empty((3,model.nv))
    f=np.empty(6)
    for j,c in enumerate(data.contact):
        g,h=sorted(c.geom)
        if g!=0 or h not in lookup or c.efc_address<0:continue
        mj.mj_contactForce(model,data,j,f)
        mj.mj_jac(model,data,jp,None,c.pos,model.geom_bodyid[h])
        v=jp[:2]@vi
        k=lookup[h]
        load[k]+=f[0]
        sq[k]+=f[0]*(v@v)
    return load,sq


def integrate(cmd,t,params,names,slot,ordinal):
    phase.WORK=policy_clock.WORK=HERE
    actor=phase.independent(cmd,t,old.LAG,params)
    w=actor.world
    m,d=w.model,w.data
    ids=w.vi[-4:]
    lookup={g:j for j,g in enumerate(wheel_ids(m,names))}
    require(m.opt.timestep==.0005 and np.all(m.dof_damping[ids]==1.) and
            not np.any(m.dof_frictionloss[ids]) and not np.any(d.qfrc_applied),'basis')
    mode=switch_slots(actor.walking)
    require(0<=ordinal<=mode.max(),'switch index')
    enabled=(mode==ordinal) if ordinal else np.ones_like(mode,dtype=bool)
    advance=mj.mj_step
    n=0
    power=np.zeros((len(t)*40,4))
    loads=np.empty((len(t),4))
    slip=np.empty_like(loads)
    start=-1
    def step(model,data):
        nonlocal n,start
        sample=n%40==0
        if sample:qv=data.qvel.copy()
        k=len(actor.targets)-1
        if slot and (not ordinal or (k>=0 and enabled[k])):
            if start<0:start=n
            v=data.qvel[ids]
            f=force(v,slot)
            data.qfrc_applied[ids]=f
            power[n]=v*f
        else:
            data.qfrc_applied[ids]=0.
        advance(model,data)
        if sample:
            loads[n//40],slip[n//40]=contacts(model,data,qv,lookup)
        n+=1
    states=[];speed=[]
    with patch.object(mj,'mj_step',step):
        for _ in t:
            states.append(record(actor))
            speed.append(d.qvel[:2].copy())
            actor.step(None)
    x=np.asarray(states)
    u=np.asarray(actor.targets)
    switches=np.flatnonzero(np.diff(mode,prepend=0)>0)
    require(np.all(u[switches,-4:,4]==5) and np.all(u[switches-1,-4:,4]==3)
            and not np.any(u[switches,-4:,1]),'simulated switch')
    require(n==40*len(t) and not any(a.number for a in d.warning) and power.max()<=0.
            and np.isfinite(x).all() and np.isfinite(u).all() and np.isfinite(power).all(),'physics')
    if ordinal:require(t[0]+start*500_000==actor.ticks[switches[ordinal-1]],'late intervention')
    return dict(t=t,x=x,axes=names,vxy=np.asarray(speed),mit=u,tick=actor.ticks,switch=actor.ticks[switches],
                start=start,work_J=power.reshape(-1,40,4).sum(1)*.0005,loads_N=loads,
                contact_sq_N_m2s2=slip)


def file(out,key,slot,ordinal=0):
    return out/f'{key}_{slot}_{ordinal}.npz'


def run(job):
    out,key,slot,ordinal=job
    args,label=CONTEXT[key]
    z=integrate(**args,slot=slot,ordinal=ordinal)
    if not slot:
        proof=json.loads(RECEIPT.read_text())['traces'][key][label]
        for name,field in [('states','x'),('mit','mit')]:
            require(hashlib.sha256(z[field].tobytes()).hexdigest()==proof[name],'archived baseline '+name)
    elif ordinal:
        with np.load(file(out,key,0)) as base:
            for times,key2 in [('t','x'),('tick','mit')]:
                i=z[times]<=z['switch'][ordinal-1]
                np.testing.assert_array_equal(z[key2][i],base[key2][i])
    with file(out,key,slot,ordinal).open('xb') as f:np.savez_compressed(f,**z)
    print(key,slot,ordinal,round(z['work_J'].sum(),4),flush=True)


def jobs(out,keys,slots,paired=False):
    CONTEXT.clear()
    for key,raw,args,label in read(keys):
        CONTEXT[key]=args,label
    todo=[(out,k,s,i) for s in slots for k in keys for i in
          (range(1,3 if k in CHECK else 2) if paired else [0])]
    with ProcessPoolExecutor(3,mp_context=multiprocessing.get_context('fork')) as pool:
        list(pool.map(run,todo))
    CONTEXT.clear()


if __name__=='__main__':
    out=Path(sys.argv[1])
    out.mkdir()
    jobs(out,DEV,GRID)
