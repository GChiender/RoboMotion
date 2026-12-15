"""Use only the prefix to forecast held leg observations. Never feed back measured pose in flight."""
import sys
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
from pathlib import Path
import numpy as np
from . import repeat,clocks
from .context import HERE,load,write
from s2r_pivot import free
from s2r_pivot.free import prior,MS,STEP,sha,base,phase,require,DEV,CHECK
from s2r_transfer.timed import sequence
from s2r_sweep.clock_review import table
from s2r_prefix import score,turns

def ages(index,first):
    phase=(index-first)%256
    return np.where(phase<3,phase+1,0)

def plan(key,raw,start):
    # Truncate all time streams before computing the schedule.
    end={k:raw[k].searchsorted(start) for k in ('send_ns','raw_target_send_ns','raw_imu_send_ns','cmd_t')}
    data={'joint_names':raw['joint_names']}
    for t,fields in [('send_ns',['q','dq']),('raw_target_send_ns',['raw_target']),
                     ('raw_imu_send_ns',['raw_imu']),('cmd_t',['cmd'])]:
        for f in [t]+fields:data[f]=raw[f][:end[t]]
    best=clocks.choose(clocks.prefix(key,data,start))
    tx=data['raw_target_send_ns']
    t=data['send_ns']
    imu=data['raw_imu_send_ns']
    targets=data['raw_target']
    uids=repeat.prior.ticks(targets[-120:])[-10:]+len(tx)-120
    j=t.searchsorted(tx[uids])-1-best['joint']
    i=imu.searchsorted(tx[uids])-1-best['imu']
    require(np.all(np.diff(uids)==10),'standing clock')
    age=np.median(tx[uids]-t[j])
    gyr=np.median(tx[uids]-imu[i])
    num=int(np.rint(np.median(j+10*np.arange(10,0,-1))))-len(t)
    leg=np.arange(16)%4!=3
    match=np.logical_and.reduce([np.diff(data[k][-1401:,leg],axis=0)==0 for k in ('q','dq')]).all(1)
    cycles=repeat.triples(match)-1400
    require(len(cycles)>=5 and (np.diff(cycles[-5:])==256).all(),'pre history')
    return dict(series=key,first=int(cycles[-1])+256,index=num,age_ns=int(age),gyro_ns=int(gyr),
              j_ticks=int(np.rint(age/STEP)),i_ticks=int(np.rint(gyr/STEP)),last_ns=int(t[-1]),start_ns=int(start))

def configure(r,meta,clock,variant):
    jt,it=(4,10) if clock=='fixed' else (meta['j_ticks'],meta['i_ticks'])
    r.events=sequence(jt,it,sorted(set(map(int,r.delay[:,0]))))
    r.log.clear()
    indices=meta['index']+np.arange(len(r.ticks))*5
    delay=ages(indices,meta['first']+128*int(variant=='shift'))
    if variant=='plain':delay[:]=0
    fires=np.flatnonzero(r.fire)
    delay[3+20*np.arange(len(delay))-jt-4*delay<0]=0  # No simulated history before initialization.
    target=3+20*fires-jt-4*delay[fires]
    needed=set(map(int,target[delay[fires]>0]))
    saved={}
    original=r._advance
    actor=r.actor.step
    tick=0
    lookup=sorted(needed)
    def step(mit,n):
        nonlocal tick
        end=tick+n
        if lookup and lookup[0]<=end:
            at=lookup.pop(0)
            require(tick<at and (not lookup or end<lookup[0]),'lag clock')
            original(mit,at-tick)
            saved[at]=(r.data.qpos[r.qi[:12]],r.data.qvel[r.vi[:12]])
            tick=at
        if end>tick:original(mit,end-tick)
        tick=end
    used=[]
    def policy(w,g,q,v,cmd):
        ix=len(used)
        require(20*fires[ix]+3==tick,'policy clock')
        dt=int(delay[fires[ix]])
        used.append((tick,dt))
        if dt:
            q=q.copy();v=v.copy()
            q[:12],v[:12]=saved.pop(int(target[ix]))
        return actor(w,g,q,v,cmd)
    r._advance=step
    r.actor.step=policy
    return used,saved,lookup

def run(job):
    out,key,args,seed,p,clock,variant=job
    original=phase.independent
    current=[]
    def startup(*args):
        r=original(*args)
        prior.install(r,seed,'full')
        current.append(configure(r,p,clock,variant))
        return r
    with patch.object(base,'HERE',HERE),patch.object(phase,'independent',startup):
        z=base.integrate(**args,slot=0,ordinal=0)
    if clock=='fixed' and variant=='plain':
        ref=free.original(key,'full')
        for k in z:np.testing.assert_array_equal(z[k],ref[k])
    used,saved,lookup=current[0]
    require(not saved and not lookup,'incomplete usage')
    z['sample']=np.asarray(used)
    f=out/f'{key}_{clock}_{variant}.npz'
    with f.open('xb') as stream:np.savez_compressed(stream,**z)
    print(key,clock,variant,len(used),sum(d>0 for _,d in used),flush=True)
    return f.name,sha(f)

def execute(dest,n):
    dest.mkdir()
    repeat.policy_clock.WORK=HERE
    tasks=[];plans=[]
    for keys in (DEV,CHECK):
        for key,raw,args,ev in free.source(keys):
            p=plan(key,raw,args['t'][0])
            plans.append(p)
            seed=prior.inputs('D1' if key=='D12' else key,raw,args)
            tasks.extend((dest,key,args,seed,p,c,v) for c in ('fixed','aligned') for v in ('plain','period','shift'))
    table(dest,'预估',plans)
    write(dest/'设计.json',dict(code=sha(Path(__file__)),plan=sha(HERE/'周期计划.md'),source=sha(dest/'预估.csv'),
           inputs=plans,device=False))
    with ProcessPoolExecutor(n) as pool:records=dict(pool.map(run,tasks))
    write(dest/'回执.json',dict(files=records,plan=sha(dest/'设计.json')))

if __name__=='__main__':execute(Path(sys.argv[1]),int(sys.argv[2]))
