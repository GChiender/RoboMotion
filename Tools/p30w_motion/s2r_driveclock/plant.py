"""Snapshot a clean policy rollout and fork it to replay only short recorded MIT tapes."""
import copy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
import numpy as np
from s2r_wheelhold.roll import Monitor,GRID,WHEELS
from s2r_wheelhold.mitplant_run import replay,held
from s2r_station.lateral_math import held as sample
from s2r_waitstation.sign_math import opening,mode,phase
from .recording import sim,lat,require,real,MS,records,extract
from .steps import detect,compare
STEP=sim.STEP

def predict(key,r,a,picks):
    native=sim.phase.transfer.Independent
    def build(cmd,*args):
        return native(dict(cmd,cmd=np.zeros_like(cmd['cmd'])),*args)
    mon=Monitor(len(a['t'])*40,GRID['SR9'])
    state={}
    install,step=mon.install,mon.step
    def capture(run,p,branch):
        value=install(run,p,branch)
        state['world']=run.world
        return value
    def tap(m,d):
        if mon.ready and mon.i in picks:state[mon.i]=copy.copy(d)
        step(m,d)
    mon.install,mon.step=capture,tap
    with TemporaryDirectory() as tmp,patch.object(sim.prior.past,'HERE',Path(tmp)),patch.object(sim.phase.transfer,'Independent',build):
        seed=sim.prior.inputs(key,r,a)
        previous=max(seed[k] for k in ('joint_ns','imu_ns','mit_ns','cmd_ns'))
        require(previous<a['t'][0] and set(a)=={'t','params','cmd','names'},'future feedback')
        z,_=mon.integrate(a,seed,Path(tmp))
    times=np.r_[z['tick'][0]+np.arange(-300,0)*10*MS,z['tick']]
    np.testing.assert_array_equal(lat.shape(a['cmd'],times,1450,'sync')[300:],z['shaped'])
    require(set(state)==set(picks)|{'world'} and sim.base.old.LAG==1450,'snapshots')
    return z,state,int(previous)

def short(clock,world,start,tx,tape,t0,t,lag):
    delay=np.repeat([4*MS,0,lag],[4,8,4]).astype(np.int64)
    controls=held(tx,tape,clock,delay)
    alt=controls.copy()
    i=clock.searchsorted(t0+lag)
    alt[i:,12:]=controls[i-1,12:]
    va,_=replay(world,start,controls)
    vb,_=replay(world,start,alt)
    np.testing.assert_array_equal(va[:i+1],vb[:i+1])
    x=sample(clock,va[:,38:],t,STEP)
    y=sample(clock,vb[:,38:],t,STEP)
    return x,x-y,va[0],int(clock[i]-t0)

def local(key,r,a,perm,events,z,state):
    result=[]
    jobs=defaultdict(list)
    for k,j in events:jobs[k].append(j)
    tx=r['raw_target_send_ns']
    tape=r['raw_target'][:,perm,:6]
    jt=r['send_ns']
    for k,wheels in jobs.items():
        t0=tx[k]
        i=(t0-16*MS-a['t'][0])//STEP
        clock=a['t'][0]+(i+np.arange(72))*STEP
        ix=np.arange(*jt.searchsorted([t0-14*MS,t0+19*MS]))
        t=jt[ix]
        branches=[short(clock,state['world'],state[i],tx,tape,t0,t,lag) for lag in [0,11*STEP]]
        for _,_,x,_ in branches:np.testing.assert_array_equal(x,z['history'][i])
        for j in wheels:
            dv=tape[k,12+j,1]-tape[k-1,12+j,1]
            sign=np.sign(dv)
            v=r['dq'][ix,perm[12+j]]
            neg=slice(ix[0]-4,ix[-1]+1)
            null=detect(jt[neg],r['dq'][neg,perm[12+j]],t0-10*MS,sign,10)
            early=detect(t,v,t0,sign,10)
            obs=detect(t,v,t0,sign)
            out=dict(clip=key,axis=WHEELS[j],event_ns=int(t0),seed_ns=int(clock[0]),delta=float(dv),
                     null=int(null is not None),early=int(early is not None),real_ms=obs and obs[1],
                     real_lo=obs and obs[0],real_confirm=obs and obs[2])
            for th in (.025,.1):
                e=detect(t,v,t0,sign,threshold=th)
                out["real_s%d"%int(th*1000)]=e and e[1]
            for name,(x,caused,_,sent) in zip(('base','delay'),branches,strict=True):
                for th in (.025,.1):
                    e=detect(t,x[:,j],t0,sign,threshold=th)
                    out[name+"_s%d"%int(th*1000)]=e and e[1]
                simedge=detect(t,x[:,j],t0,sign)
                control=detect(t,caused[:,j],t0,sign)
                d=compare(obs,simedge)
                out.update({name+'_ms':simedge and simedge[1],name+'_lo':simedge and simedge[0],
                  name+'_diff':d and d[0],name+'_screen':d[3] if d else 'missing',name+'_execution_ms':sent/MS,
                  name+'_contrast_ms':control and control[1],name+'_confirm':simedge and simedge[2]})
            result.append(out)
    return result

def free(key,on,off,r,a,perm,z):
    tx=r['raw_target_send_ns']
    jt=r['send_ns']
    j=(jt>=on-500*MS)&(jt<off+200*MS)
    m=(tx>=on-500*MS)&(tx<off+190*MS)
    t,u=jt[j],tx[m]
    h=z['history']
    grid=a['t'][0]+np.arange(len(h))*STEP
    v=sample(grid,h[:,38:],t,STEP)
    obs=r['dq'][j][:,perm[-4:]]
    real_m=r['raw_target'][m][:,perm[-4:],:6]
    sim_m=sample(z['tick'],z['mit'][:,12:],u,10*MS)
    rows=[]
    for i,axis in enumerate(WHEELS):
        row=dict(clip=key,axis=axis,free_rmse=real.rms((v-obs)[t>=on,i]))
        for label,x,y in [('real',obs,real_m),('sim',v,sim_m)]:
            result=opening(t,x[:,i],on,off)
            bracket=mode(u,y[:,:,4],on,off,4*MS)
            idx=np.flatnonzero((u>=on)&(u<off)&(y[:,i,1]!=0))
            event=(u[idx[0]]-on)/MS if len(idx) else None
            valid=result['status']=='observed'
            row.update({label+'_phase':phase(result,bracket) if valid else 'missing',label+'_status':result['status'],
                label+'_target_ms':event,label+'_motion_ms':result['hi_ms'] if valid else None,
                label+'_kd3_ms':(bracket[1]-on)/MS})
        rows.append(row)
    return rows

def process(case):
    key,on,off,r,a,perm,gaps,events=case
    tx=r['raw_target_send_ns']
    picks={(tx[k]-16*MS-a['t'][0])//STEP for k,j in events}
    z,state,previous=predict(key,r,a,picks)
    edges=free(key,on,off,r,a,perm,z)
    nodes=local(key,r,a,perm,events,z,state)
    require(len(nodes)==len(events),'coverage')
    print(key,len(nodes),len(picks),flush=True)
    return edges,nodes,dict(clip=key,on_ns=on,off_ns=off,start_ns=a['t'][0],seed_ns=previous,
        windows=len(picks),events=len(nodes),command_sha=real.fingerprint(r['cmd_t'],r['cmd']),
        state_sha=real.fingerprint(z['history']),mit_sha=real.fingerprint(z['mit']),**gaps),r,a,z

