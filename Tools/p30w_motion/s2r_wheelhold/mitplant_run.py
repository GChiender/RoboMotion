"""Instantiate once from the pre-start state, then replace complete published MIT traces."""
from pathlib import Path
import copy
from tempfile import TemporaryDirectory
from unittest.mock import patch
import numpy as np
import mujoco as mj
from s2r_station.lateral_run import (sim,turn_score,require,real,src,MS,sha,fingerprint,
                                     NAMES,INDEX,extract,load)
from s2r_prefix.edge_probe import held
from .mitplant_math import swap,ARMS,probe,PROBES,order as axis_order
STEP=sim.STEP
BASE=real.ROOT/'unit_tests/task_p30w_s2r_station/lateral'
HERE=real.ROOT/'unit_tests/task_p30w_s2r_wheelhold/mitplant'
SOURCE='3b7da2aeba216078cfd5e45e8ddeee63de8987a965bb76c6dbc002afe658e79c'


def check():
    manifest=BASE/'SHA256SUMS'
    require(sha(manifest)==SOURCE,'reference')
    for line in manifest.read_text().splitlines():
        key,name=line.split('  ',1)
        require(sha(real.ROOT/name)==key,name)


def cases():
    check()
    data,digests=load()
    _,_,template,_=sim.archive('CL2')
    for row in real.load_rows(INDEX/'脉冲.csv'):
        name=row['clip']
        if name not in NAMES:continue
        base,=(x for x in real.load_rows(BASE/'正式/全段.csv') if x['clip']==name and x['lead_cutoff_ms']=='2620')
        raw,args,gaps=extract(data,row,template,2620)
        require(np.array_equal(raw['joint_names'],src.NAMES) and base['start_ns']==str(args['t'][0]),'same input')
        yield row,raw,args,base,gaps,digests


def reference(raw,args,base):
    name=base['clip']
    transfer=sim.phase.transfer
    independent=transfer.Independent
    prior=sim.prior.install
    state={}
    def initialize(command,*inputs):
        require(set(command)=={'cmd','cmd_board_ns'} and not command['cmd'][:,[0,2]].any(),'lateral only')
        return independent(dict(command,cmd=np.zeros_like(command['cmd'])),*inputs)
    def capture(r,p,mode):
        result=prior(r,p,mode)
        require(mode=='full' and not state,'seed once')
        state.update(world=r.world,start=copy.copy(r.world.data),old=r.world.previous.copy(),
                     delay=r.delay[:,0].astype('int64')*STEP)
        return result
    with TemporaryDirectory(dir=HERE) as tmp,patch.object(sim.prior.past,'HERE',Path(tmp)),\
        patch.object(sim,'HERE',Path(tmp)),patch.object(transfer,'Independent',initialize),\
        patch.object(sim.prior,'install',capture):
        initial=sim.prior.inputs(name,raw,args)
        prior_ns=max(initial[k] for k in ('cmd_ns','joint_ns','imu_ns','mit_ns'))
        require(prior_ns==int(base['last_seed_ns'])<args['t'][0],'future sample')
        z=sim.integrate(args,initial,'base',None,None)
    require(not z['events'][:,4].any() and sim.base.old.LAG==1450,'no updates')
    for key,target in [('history','state'),('mit','mit'),('shaped','se2'),('sensor','sensor')]:
        require(fingerprint(z[key])==base[target+'_sha'],target)
    return z,state


def replay(world,start,controls,monitor=None):
    """PD derived only from current simulated q and v. No external measurement stream."""
    model=world.model
    d=copy.copy(start)
    trace=np.empty((len(controls),42))
    torque=np.empty((len(controls),16))
    bound=np.minimum(controls[:,:,5],world.limit)
    require(np.isfinite(controls).all() and np.all(bound>0),'control limits')
    for i,u in enumerate(controls):
        qpos=d.qpos[world.qi]
        qvel=d.qvel[world.vi]
        trace[i,:7]=d.qpos[:7]
        trace[i,7:10]=d.qvel[3:6]
        trace[i,10:26]=qpos
        trace[i,26:]=qvel
        q,v,ff,kp,kd,_=u.T
        tau=ff+kp*(q-qpos)+kd*(v-qvel)
        torque[i]=np.clip(tau,-bound[i],bound[i])
        d.ctrl[world.ai]=torque[i]
        mj.mj_step(model,d)
        if monitor is not None:monitor(i,d)
    require(not any(w.number for w in d.warning) and np.isfinite(trace).all() and
        np.isfinite(torque).all() and abs(d.time-start.time-len(trace)*.0005)<1e-8,'integration')
    return trace,torque


def branches(raw,args,row,z,state):
    clock=args['t'][0]+np.arange(len(z['history']))*STEP
    on=int(row['start_ns'])
    lag=state['delay']
    require(np.array_equal(lag,np.repeat([4,0],[4,12])*MS),'delivery')
    # The SR9 controller has a pending pre-start target before its first scheduled decision.
    frozen=held(np.r_[z['tick'][0]-10*MS,z['tick']],np.concatenate([state['old'][None],z['mit']]),clock,lag)
    axes=list(args['names'])
    order=axis_order(raw['joint_names'],axes)
    tx=raw['raw_target_send_ns']
    tape=raw['raw_target'][:,order,:6]
    full=clock.copy()
    original=frozen
    for arm in (*ARMS,*PROBES):
        limit=len(full) if arm in ARMS else full.searchsorted(on+300*MS)
        clock,frozen=full[:limit],original[:limit]
        if arm in ARMS:
            u=swap(clock,tx,tape,lag,frozen,arm,on)
        else:
            k=tx.searchsorted(on)-1
            part=tape[k:tx.searchsorted(on+300*MS)]
            require(np.all(part[:,:12,1:]==tape[k,:12,1:]) and np.all(part[:,12:,4]==5),'probe stationarity')
            u=probe(clock,tx,tape,lag,frozen,arm,on)
        x,tau=replay(state['world'],state['start'],u)
        diff=np.flatnonzero(np.any(frozen!=u,axis=(1,2)))
        same=len(clock) if not len(diff) else int(diff[0])+1
        np.testing.assert_array_equal(x[:same],z['history'][:same])
        if arm=='frozen':require(not len(diff),'replay')
        if arm=='shared' or arm in PROBES:require(len(diff) and clock[diff[0]]>=on,'early publication')
        yield arm,x,tau,u,clock,same
