"""Frozen SR9 controller rollouts. A mixed policy input never resets the physical state."""
from pathlib import Path
import json,sys
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import numpy as np
from s2r_gapstudy.isolate_run import (MS,STEP,split,base,real,sim,predict,sample,require,sha,raw,roll,angles,AXES,original)
from s2r_unified.audit import save,load
from s2r_frameguard.motion_score import pose
from .feedback import BASE,FIT,FIELDS,CANDIDATES,ERRORS,previous,combine,select

PARENT=real.ROOT/'unit_tests/task_p30w_s2r_gapstudy'
PIN='43323879eecbc8fac2cdcec7c7a6bf883d74f8aa52ad770f080e5592fc465894'
HERE=PARENT.parent/'task_p30w_s2r_support/main'
PROBES=('C184','D7','D9')
def audit():
    require(sha(PARENT/'SHA256SUMS')==PIN and sha(raw.URDF)==raw.SHA,'archive')
    original()
    return {f.name:sha(f) for f in (HERE/'plan.md',Path(__file__),Path(__file__).with_name('feedback.py'))}

@lru_cache(None)
def source(key):
    if key.startswith('D'):
        _,r,a,parts=split(None)
        if key=='D9':
            # New stationary initialization. D7 starts on the same 20 ms grid.
            g=a['t'][0]+24340*MS
            require(0<parts[2][1]-g<210*MS,'D9 alignment')
            a=dict(a,t=a['t'][a['t']>=g])
        return r,a
    if key=='C184':return roll.ref.source('C184')[:2]
    require(key in FIT,'unknown')
    _,r,a,_=sim.archive(key)
    return r,a

def feed_data(r,runner,p):
    ticks=runner.ticks
    st,it,mt=[r[k] for k in ('send_ns','raw_imu_send_ns','raw_target_send_ns')]
    for t,maxgap in [(st,4),(it,10),(mt,4)]:
        use=t[t.searchsorted(ticks[0])-3:t.searchsorted(ticks[-1])+1]
        require(0<np.min(np.diff(use)) and np.max(np.diff(use))<=maxgap*MS,'discontinuity')
    j=previous(st,ticks)
    k=previous(it,ticks,skip=1,limit=16*MS)
    b=previous(mt,ticks,reserve=MS,limit=4*MS)
    # Validate board cycle against actual emitted records, never feed the new target.
    require(np.max(abs(mt[b+1]-ticks))<MS//2,'cycle slip')
    imu=r['raw_imu'][k]
    channels=(imu[:,3:6],sim.prior.past._gravity(imu),r['q'][j][:,p],r['dq'][j][:,p],r['raw_target'][b][:,p,:6])
    return channels,np.c_[ticks,st[j],it[k],mt[b],mt[b+1]],r['raw_target'][b+1][:,p,:6]

def engine(label,choices,mask,diagnostic):
    r,c=source(label)
    a=dict(c,t=c['t'][:200]) if diagnostic else c
    require(len(a['t'])>=200 and tuple(a['names'])==AXES,'time support')
    p=base.order(r['joint_names'],AXES)
    original_install=sim.prior.install
    record={}
    def install(runner,*args):
        used=original_install(runner,*args)
        require(choices in CANDIDATES and not mask or diagnostic and choices==BASE,'clock group')
        runner.events=sim.phase.transfer.timed.sequence(*choices,[0,8])
        if diagnostic:
            channels,clocks,actual=feed_data(r,runner,p)
            action=runner.actor.feed.action
            record.update(clocks=clocks,actual=actual,fired=np.flatnonzero(runner.fire))
            # Install just outside the wheel-offset wrapper, since observed wheels
            # already use the absolute encoder coordinates and must not be shifted.
            feed=runner.actor.feed
            send=action
            offset=used[2]
            def execute(walking,w,g,q,dq,speed,old=None):
                i=len(runner.targets)
                signals=tuple(x[i] for x in channels)
                ow,og,oq,od,old=combine(mask,(w,g,q,dq,old),signals)
                if mask&16:
                    # The stock wrapper adds the pre-start wheel reference once.
                    oq[12:]-=offset
                return send(walking,ow,og,oq,od,speed,old)
            if mask:feed.action=execute
        return used
    with patch.object(sim.prior,'install',install):
        z,_,prev=predict('D1' if label.startswith('D') else label,r,a,set())
    return a,r,p,z,record,prev

def run(job):
    label,choice,mask,diag=job
    a,r,p,z,log,prev=engine(*job)
    x=z['history'];grid=a['t'][0]+np.arange(len(x))*STEP;end=grid[-1]+STEP
    start=grid[0]
    meta=dict(clip=label,group='channel' if diag else 'autonomous',joint=choice[0]/2,imu=choice[1]/2,
        mask=mask,logged=''.join(key for j,key in enumerate(FIELDS) if mask&(1<<j)) or 'none')
    mt=r['raw_target_send_ns'];j=r['send_ns'];it=r['raw_imu_send_ns']
    idx=slice(*j.searchsorted([start,end]))
    times=j[idx]
    require(np.diff(times).max()<=4*MS and 0<=times[0]-start<4*MS and end-times[-1]<=4*MS,'feedback gap')
    obs=sample(grid,x,times,STEP)
    err=np.c_[obs[:,10:22]-r['q'][idx][:,p[:12]],obs[:,38:42]-r['dq'][idx][:,p[12:]]]
    ii=slice(*it.searchsorted([start,end]))
    t=it[ii]
    est=sample(grid,x,t,STEP)
    actual=r['raw_imu'][ii]
    _,_,tilt=pose(t,actual,est)
    cross=np.flatnonzero(tilt>15.)
    when=(int(t[cross[0]]-start)/1e9) if len(cross) else None
    row=angles(meta,r,z,grid,start,end)
    row.update(steps=len(x),history=real.fingerprint(x),control=real.fingerprint(z['mit']),command=real.fingerprint(a['cmd']['cmd_board_ns'],a['cmd']['cmd']),
        cutoff_ns=prev,t0=start,leg=real.rms(err[:,:12]),wheel=real.rms(err[:,12:]),peak_deg=float(max(tilt)),first_s=when,
        prefix_peak_deg=max(tilt[t<start+400*MS]),min_z=x[:,2].min(),joint_count=len(times))
    if diag:
        hit=log['fired'];clock=log['clocks'][hit]
        mag=np.abs(z['mit'][hit]-log['actual'][hit])
        correct=(mag<=np.array([1e-6,1e-5,1e-8,1e-8,1e-8,1e-8])).all(axis=(1,2))
        row.update(updates=len(hit),matches=int(correct.sum()),mit_leg=real.rms(mag[:,:12,0]),
            mit_wheel=real.rms(mag[:,12:,1]),clock=real.fingerprint(clock))
        if not mask:
            check=[dict(clip=label,update=i,tick=t0,joint=u,imu=v,old_target=o,paired_target=b)
                   for i,(t0,u,v,o,b) in enumerate(clock)]
        else:check=[]
    else:check=[]
    axes=[dict(**meta,axis=key,unit='rad' if i<12 else 'rad/s',rmse=real.rms(err[:,i]),
               first_400ms=real.rms(err[times<start+400*MS,i])) for i,key in enumerate(AXES)]
    if label=='D7' and not mask:
        native=next(r for r in real.load_rows(PARENT/'isolate/正式/替换.csv') if r['group']=='native')
        require(row['history']==native['state_sha'],'D7 regression')
    if label=='D12' and choice==BASE:
        expected=load(PARENT/'motion/正式/来源.json')
        require(expected['states']==row['history'] and expected['policy']==row['control'],'full D regression')
    return row,axes,check

def launch(jobs,dest,n):
    proof=audit()
    with ProcessPoolExecutor(n) as pool:results=list(pool.map(run,jobs))
    dest.mkdir()
    rows=[r for r,_,__ in results]
    save(dest,'试验',rows)
    save(dest,'逐轴',[v for _,a,_ in results for v in a])
    trace=[v for _,_,c in results for v in c]
    if trace:save(dest,'时标',trace)
    with (dest/'来源.json').open('x') as f:json.dump(proof,f,indent=2)
    print('runs',len(rows),sum(x['steps'] for x in rows),flush=True)
    return rows

if __name__=='__main__':
    mode,name,n=sys.argv[1:];dest=Path(name)
    if mode=='channels':jobs=[(k,BASE,i,True) for k in PROBES for i in range(64)]
    elif mode=='fit':jobs=[(k,a,0,False) for k in FIT for a in CANDIDATES]
    elif mode=='transfer':
        d=load(dest.parent/'冻结.json')
        require(d['fit']==sha(dest.parent/'标定/试验.csv') and d['code']==audit(),'not frozen')
        jobs=[('D12',v,0,False) for v in (BASE,tuple(d['challenger']))]
    else:raise ValueError('unknown')
    launch(jobs,dest,int(n))
