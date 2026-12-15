"""Run the frozen stand policy on pre-transition information only."""
import json,sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch
import numpy as np
from s2r_recovery import time_predict as p,time_history as history,time_replay as q
from . import brake_clock as c

b,g,e=p.b,p.g,p.e
T=500_000
MODES=('history','per_axis','fixed5','median','minus1','minus2','legs','distal')
PLANS=MODES+tuple(m+'_phase' for m in MODES)
TOL=np.array([1e-6,1e-5,1e-8,1e-8,1e-8,1e-8])
RMS=p.s.rms
NEED=c.need
BASE='history'
HERE=Path(__file__).resolve().parent
PLAN=HERE.parents[2]/'unit_tests/task_p30w_s2r_visibility/brake/plan.md'
FIELDS=('mit','gyro','leg','wheel')


def schedule(mode,lag,phases):
    NEED(mode in PLANS,'configuration')
    x=mode.split('_phase')[0]
    original=p.y.delays('full')
    mid=np.full(16,int(np.rint(np.median(lag))),dtype=int)
    delay=dict(history=original,per_axis=lag,fixed5=np.full(16,10),median=mid,
              minus1=np.maximum(0,mid-2),minus2=np.maximum(0,mid-4),
              legs=np.r_[mid[:12],original[12:]],distal=np.r_[original[:4],mid[4:12],original[12:]])[x]
    return delay,phases if mode.endswith('_phase') else (10,4)


def prefix(r,at,order):
    # A hard-cut dataset supplies the event time as a separate external input.
    NEED(all(r[k+'_board_ns'][-1]<at for k in ('imu','state','cmd','target')),'future')
    s=r['state_board_ns'];u=r['target_board_ns']
    ix=s>=at-1_020_000_000
    iy=u>=at-1_020_000_000
    state=r['state'][ix][:,order]
    NEED((state[:,:,5]==4096).all() and not state[:,:,6].any(),'diagnostics')
    lag,errs=c.fit(s[ix],u[iy],r['target'][iy][:,order],state,at)
    selected=history.select(r,at,order)
    pair=selected['imu_skip'],selected['state_skip']
    phases=tuple(int(c.age(at-r[k+'_board_ns'][-1-skip]))for k,skip in zip(('imu','state'),pair))
    with_time={**r,'target_board_ns':np.r_[u,at]}
    h,start,profile,*_=p.source(with_time,len(u))
    NEED(at==start and all(h[k][-1]<at for k in h if k.endswith('_ns')),'prefix')
    return lag,errs,phases,pair,profile,h


def signals(dense,ix,iw):
    imu=dense[ix]
    state=dense[iw]
    return imu[7:10],b.gravity(imu[3:7]),state[10:26],state[26:42]


def roll(eng,at,order,names,par,h,profile,pair,delay,phase):
    eng.delay[:,0]=delay
    record=b.record
    readings=[];inputs=[]
    def observe(a):
        item=record(a)
        readings.append(item)
        return item
    class Feed(b.Feed):
        def action(self,walking,w,down,pos,vel,speed,past=None):
            now=len(inputs)*40
            if now:
                NEED(len(readings)==now+1 and max(phase)<now and min(phase)>0,'schedule')
                other=signals(readings,now-phase[0],now-phase[1])
                if phase==(10,4):
                    NEED(all(np.array_equal(x,y) for x,y in zip((w,down,pos,vel),other)),'clock')
                w,down,pos,vel=other
            inputs.append(np.r_[w,down,pos,vel])
            return super().action(walking,w,down,pos,vel,speed,past)
    with patch.object(b,'record',observe),patch.object(b,'Feed',Feed):
        z,meta,clipped=p.forecast(eng,h,at,order,names,par,profile,pair)
    NEED(len(readings)==401 and len(inputs)==10,'clock count')
    z['inputs']=np.array(inputs)
    return z,clipped


def run_task(job):
    k,r,at,order,par,z0,out=job
    eng=p.s.world()
    names=[e.AXES[n] for n in order]
    lag,errs,phases,pair,profile,h=prefix(r,at,order)
    result=dict(at=at,axes=names,par=par,lag=lag,err=errs,phases=phases,skip=pair,profile=profile)
    cache={}
    for mode in PLANS:
        delay,phase=schedule(mode,lag,phases)
        key=tuple(delay)+phase
        if key not in cache:
            cache[key]=roll(eng,at,order,names,par,h,profile,pair,delay,phase)
        z,clipped=cache[key]
        for field in ('commands','inputs','dense','H','loads','tape','contacts'):
            result[mode+'_'+field]=z[field]
        result.update({mode+'_delay':delay,mode+'_phase_age':np.array(phase),mode+'_clip':clipped})
    with np.load(z0/'预测'/(k+'.npz')) as prev:
        for name in ('axes','at','par','profile',*[BASE+'_'+s for s in ('dense','commands','H','loads','tape','contacts')]):
            np.testing.assert_array_equal(prev[name],result[name])
    with (out/(k+'.npz')).open('xb') as fp:np.savez_compressed(fp,**result)
    return dict(case=k,phases=phases,pair=pair,lag=lag.tolist(),different=len(cache),
                prefix=p.y.digest(*[r[key] for key in sorted(r)]),sha=e.sha(out/(k+'.npz')))


def forward(o,main,old,out,group):
    out.mkdir()
    z0=o/'视觉/横穿复核01/timing'
    path=o/'原厂策略闭环/坡度辨识01/冻结.json'
    NEED(e.sha(path)==p.y.gravity_run.FIXED,'gravity')
    par0=np.array(json.loads(path.read_text())['estimate']['full'])
    jobs=[]
    cases=q.TRAIN if group=='dev' else q.REVIEW
    for k,r,j,order,file in q.events(main,old):
        if k not in cases:continue
        par=par0.copy()
        if k in q.C:par[4:]=par[2:4]
        at=r['target_board_ns'][j]
        jobs.append((k,history.cut(r,at),at,order,par,z0,out))
    NEED(tuple(a[0] for a in jobs)==cases,'selection')
    with ProcessPoolExecutor(4)as pool:result=list(pool.map(run_task,jobs))
    e.write(out/'截断.json',dict(jobs=result,plan=e.sha(PLAN),code={f.name:e.sha(f)for f in [
        HERE/'brake_sim.py',HERE/'brake_clock.py',Path(b.__file__),Path(p.__file__),Path(p.y.f.__file__)]}))
    print(group,len(result),'x',len(PLANS),'distinct',sum(x['different']for x in result),flush=True)


if __name__=='__main__':
    forward(*map(Path,sys.argv[1:5]),sys.argv[5])
