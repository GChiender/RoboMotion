"""Rebuild the two references on each full sequence. Branch copies never write into the free run."""
import copy
from pathlib import Path
from unittest.mock import patch
import numpy as np
import mujoco as mj
from s2r_prefix import chain,run as prior
from s2r_prefix.run import phase,base,DEV,CHECK,MS,require,sha,load
from s2r_coasting.change_roll import row
from s2r_sweep.clock_math import jumps
from .context import HERE
STEP=MS//2
ARMS=('sr9','full')
EVENTS=(*DEV,'D1L','D1R','D2L','D2R')
REF={'连续':'6ec66292b7a1ac3797eef4672d20d4fdfb294bcfd6131ad5293f5115f1148d0a',
     '试验':'7d475ee68d60fe58bec1e7edb0f14888c399e9aaf213b14659a2deb1c2742544'}

def source(keys):
    if keys==DEV:
        for k,raw,args,_ in base.read(keys):
            yield k,raw,args,base.labels(raw,k)
    else:
        require(keys==CHECK,'split')
        raw,args,_,_=chain.setup()
        yield 'D12',raw,args,{**base.labels(raw,'D1'),**base.labels(raw,'D2')}

def original(key,branch):
    if key=='D12':
        origin='连续';meta='回执.json';name=branch+'.npz';field='hashes'
    else:
        origin='试验';meta='开发.json';name=key+'_'+branch+'.npz';field='sha'
    path=prior.HERE/origin
    require(sha(path/meta)==REF[origin],'reference table')
    h=load(path/meta)[field][branch if key=='D12' else name]
    require(sha(path/name)==h,'reference')
    with np.load(path/name) as z:return dict(z)

def inputs(k,raw,args,events,arm):
    p=prior.inputs('D1' if k=='D12' else k,raw,args)
    times=raw['raw_target_send_ns']
    order=[list(raw['joint_names']).index(n) for n in args['names']]
    blocks={}
    for name,at in events.items():
        sl=slice(times.searchsorted(at-345*MS),times.searchsorted(at+420*MS))
        tx=times[sl].copy()
        u=raw['raw_target'][sl][:,order].copy()
        j=tx.searchsorted(at)
        require(tx[j]==at and jumps(u)==0 and np.all(u[j-1,12:,4]==3) and np.all(u[j,12:,4]==5)
                and max(np.diff(tx))<=4*MS,'MIT')
        blocks[name]=(int(at),tx,u[:,:,:6])
    return k,args,p,blocks,arm

def parent(k,args,p,blocks,arm):
    phase.WORK=base.policy_clock.WORK=HERE
    clock=args['t']
    r=phase.independent(args['cmd'],clock,base.old.LAG,args['params'])
    w=r.world
    prior.install(r,p,arm)
    ref=original(k,arm)
    np.testing.assert_array_equal(clock,ref['t'])
    np.testing.assert_array_equal(r.ticks,ref['tick'])
    t=clock[0]+np.arange(len(clock)*40)*STEP
    watch=np.zeros(len(t),bool)
    ranges={}
    start={}
    for name,(at,_,_) in blocks.items():
        a=t.searchsorted(at-302*MS,'right')-1
        b=t.searchsorted(at+402*MS)
        require(0<a<b<len(t) and not np.any(watch[a:b+1]),'separate analysis')
        ranges[name]=(a,b)
        start[a]=name
        watch[a:b+1]=True
    n=0
    actual=mj.mj_step
    snapshots={}
    dense=np.empty((len(t),42))
    def tap(m,d):
        nonlocal n
        if watch[n]:
            if n in start:snapshots[start[n]]=copy.copy(d)
            dense[n]=row(w,d)
        actual(m,d)
        n+=1
    history=[]
    with patch.object(mj,'mj_step',tap):
        for _ in clock:
            history.append(base.record(r))
            r.step(None)
    require(n==len(t) and set(snapshots)==set(blocks),'time support')
    np.testing.assert_array_equal(ref['x'],history)
    np.testing.assert_array_equal(ref['mit'],r.targets)
    delays=r.delay[:,0].astype(np.int64)*STEP
    np.testing.assert_array_equal(delays,np.r_[[4*MS]*4,[0]*12])
    return w,ref,delays,[(name,snapshots[name],t[a:b+1],dense[a:b+1]) for name,(a,b) in ranges.items()]
